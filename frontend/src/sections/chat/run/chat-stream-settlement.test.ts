import assert from "node:assert/strict";
import test from "node:test";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { settleChatStreamAttempt } from "@/sections/chat/run/chat-stream-runner";
import type { ChatRunHandle } from "@/sections/chat/run/chat-run-transport";

const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  currentPdfDocumentId: null,
  currentPdfName: null,
  currentPdfPage: null,
  project_id: "project-1",
  selection: null,
};

function human(text = "prompt", selected = true): Message {
  return {
    id: "human-1",
    ...(selected
      ? {
          metadata: {
            selection: {
              document_id: "document-1",
              pages: [],
              text: "selected text",
            },
          },
        }
      : {}),
    parts: [{ text, type: "text" }],
    role: "user",
  };
}

function assistant(id: string, text: string): Message {
  return {
    id,
    parts: [{ state: "done", text, type: "text" }],
    role: "assistant",
  };
}

function harness() {
  const controller = new AbortController();
  let active = true;
  const handle: ChatRunHandle = {
    canApplyResult: () => active && !controller.signal.aborted,
    scope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
    signal: controller.signal,
  };
  return {
    handle,
    projectAssistant: () => undefined,
    retire: () => {
      active = false;
      controller.abort();
    },
  };
}

function settle(
  canonical: () => Promise<Message[]>,
  request: Parameters<typeof settleChatStreamAttempt>[0]["request"],
) {
  const { handle, projectAssistant } = harness();
  return settleChatStreamAttempt({
    context,
    handle,
    listMessages: canonical,
    operation: { expectedHumanMessageId: "human-1", kind: "submit" },
    projectAssistant,
    request,
  });
}

test("human UUID and following assistant prove completion despite payload differences", async () => {
  const result = await settle(
    async () => [
      human("server-normalized prompt", false),
      assistant("assistant-1", "answer"),
    ],
    async () => Promise.reject(new TypeError("transport lost")),
  );
  assert.equal(result.kind, "completed");
});

test("canonical latest unanswered human remains an incomplete settlement", async () => {
  const result = await settle(
    async () => [human("server-normalized prompt", false)],
    async () => Promise.reject(new Error("stream failed")),
  );
  assert.equal(result.kind, "failed");
});

test("partial failure remains interrupted after one canonical reconciliation", async () => {
  let canonicalFetches = 0;
  const result = await settle(
    async () => {
      canonicalFetches += 1;
      return [human()];
    },
    async () => ({
      messages: (async function* () {
        yield assistant("assistant-partial", "partial");
        throw new Error("stream failed");
      })(),
    }),
  );
  assert.equal(result.kind, "interrupted");
  assert.equal(canonicalFetches, 1);
  if (result.kind === "interrupted") {
    assert.equal(result.provisionalAssistantMessageId, "assistant-partial");
  }
});

test("reconciliation failure makes no durability claim but retains a partial", async () => {
  const result = await settle(
    async () => Promise.reject(new Error("fetch failed")),
    async () => ({
      messages: (async function* () {
        yield assistant("assistant-partial", "partial");
        throw new Error("stream failed");
      })(),
    }),
  );
  assert.equal(result.kind, "interrupted");
  if (result.kind === "interrupted") {
    assert.equal(result.error.message, "stream failed");
  }
});

test("edit completion uses replacement identity rather than payload equality", async () => {
  const { handle, projectAssistant } = harness();
  const result = await settleChatStreamAttempt({
    context,
    handle,
    listMessages: async () => [
      human("server-normalized edit", false),
      assistant("assistant-new", "answer"),
    ],
    operation: {
      expectedHumanMessageId: "human-1",
      kind: "edit",
      replacedAssistantMessageId: "assistant-old",
    },
    projectAssistant,
    request: async () => ({
      messages: (async function* () {
        yield assistant("assistant-new", "answer");
      })(),
    }),
  });
  assert.equal(result.kind, "completed");
});

test("retired failure performs no canonical reconciliation", async () => {
  const { handle, projectAssistant, retire } = harness();
  let canonicalFetches = 0;
  const result = await settleChatStreamAttempt({
    context,
    handle,
    listMessages: async () => {
      canonicalFetches += 1;
      return [];
    },
    operation: { expectedHumanMessageId: "human-1", kind: "submit" },
    projectAssistant,
    request: async () => {
      retire();
      throw new DOMException("stopped", "AbortError");
    },
  });
  assert.deepEqual(result, { kind: "retired" });
  assert.equal(canonicalFetches, 0);
});
