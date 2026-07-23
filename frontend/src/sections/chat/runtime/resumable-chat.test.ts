import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { AssistantChatTransport } from "@assistant-ui/react-ai-sdk";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  isTerminalUiMessageStreamEvent,
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

const fixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);
const apiUrl = "http://api.test/backend-path";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");

async function fixtureBytes(name: "success" | "error") {
  return new Uint8Array(await readFile(new URL(`${name}.sse`, fixtureRoot)));
}

async function drain(stream: ReadableStream<unknown>): Promise<void> {
  const reader = stream.getReader();
  while (!(await reader.read()).done) {
    // The pinned parser and resumable terminal tap both run while draining.
  }
}

test("thread storage scopes IDs by API origin and canonical thread", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA } satisfies ResumableChatScope;
  const scopeB = { apiUrl, threadId: threadB } satisfies ResumableChatScope;
  const storageA = createThreadResumableStorage(() => scopeA);
  const storageB = createThreadResumableStorage(() => scopeB);

  storageA.beginStreamIdCapture(scopeA);
  storageA.setStreamId("stream-a");
  storageB.beginStreamIdCapture(scopeB);
  storageB.setStreamId("stream-b");

  assert.notEqual(
    resumableChatStorageKey(scopeA),
    resumableChatStorageKey(scopeB),
  );
  assert.match(resumableChatStorageKey(scopeA), /http%3A%2F%2Fapi\.test/);
  assert.equal(storageA.getStreamId(), "stream-a");
  assert.equal(storageB.getStreamId(), "stream-b");
  storageA.clear();
  assert.equal(storageA.getStreamId(), null);
  assert.equal(storageB.getStreamId(), "stream-b");
  storageB.clear();
});

test("an unresolved draft cannot read or overwrite a canonical stream ID", () => {
  window.sessionStorage.clear();
  const canonicalScope = { apiUrl, threadId: threadA };
  const canonicalStorage = createThreadResumableStorage(() => canonicalScope);
  canonicalStorage.beginStreamIdCapture(canonicalScope);
  canonicalStorage.setStreamId("canonical-stream");

  let draftScope: ResumableChatScope | null = null;
  const draftStorage = createThreadResumableStorage(() => draftScope);
  assert.equal(draftStorage.getStreamId(), null);
  assert.throws(
    () => draftStorage.setStreamId("draft-stream"),
    /without a submission scope/,
  );
  draftStorage.clear();
  assert.equal(canonicalStorage.getStreamId(), "canonical-stream");

  draftScope = { apiUrl, threadId: threadB };
  assert.equal(draftStorage.getStreamId(), null);
  canonicalStorage.clear();
});

test("blocked session storage retains the mounted runtime's in-memory ID", () => {
  const descriptor = Object.getOwnPropertyDescriptor(window, "sessionStorage");
  Object.defineProperty(window, "sessionStorage", {
    configurable: true,
    get() {
      throw new DOMException("blocked", "SecurityError");
    },
  });
  try {
    const memoryScope = {
      apiUrl,
      threadId: threadA,
    };
    const storage = createThreadResumableStorage(() => memoryScope);
    storage.beginStreamIdCapture(memoryScope);
    storage.setStreamId("memory-stream");
    assert.equal(storage.getStreamId(), "memory-stream");
    storage.clear();
    assert.equal(storage.getStreamId(), null);
  } finally {
    if (descriptor) {
      Object.defineProperty(window, "sessionStorage", descriptor);
    } else {
      Reflect.deleteProperty(window, "sessionStorage");
    }
  }
});

test("terminal detector recognizes finish and sanitized stream error only", () => {
  const bytes = new Uint8Array();
  assert.equal(
    isTerminalUiMessageStreamEvent(bytes, 'data: {"type":"text-delta"}\n\n'),
    false,
  );
  assert.equal(
    isTerminalUiMessageStreamEvent(
      bytes,
      'data: {"type":"data-tool-result","data":{"type":"error"}}\n\n',
    ),
    false,
  );
  assert.equal(
    isTerminalUiMessageStreamEvent(bytes, 'data: {"type":"finish"}\n\n'),
    true,
  );
  assert.equal(
    isTerminalUiMessageStreamEvent(bytes, 'data: {"type":"error"}\n\n'),
    true,
  );
});

test("Stop can wait for the current POST to publish its stream ID", async () => {
  window.sessionStorage.clear();
  const storage = createThreadResumableStorage(() => ({
    apiUrl,
    threadId: threadA,
  }));
  const signal = new AbortController().signal;
  const scope = { apiUrl, threadId: threadA };
  storage.beginStreamIdCapture(scope);
  const pendingIdentity = storage.waitForActiveStream(signal);
  storage.setStreamId("delayed-header-stream");

  assert.deepEqual(await pendingIdentity, {
    scope,
    streamId: "delayed-header-stream",
  });
  storage.clear();
});

test("overlapping stream ID capture fails with a fixed invariant", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  const storage = createThreadResumableStorage(() => scopeA);
  storage.beginStreamIdCapture(scopeA);

  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );
  storage.settleStreamIdCapture();
  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );
  storage.clear();
  storage.beginStreamIdCapture(scopeB);
  storage.setStreamId("active-stream-b");
  assert.throws(
    () => storage.beginStreamIdCapture(scopeA),
    /stream ID capture is already active/,
  );
  storage.clear();
});

test("headerless capture settles waiters but retains its owner until clear", async () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);
  const signal = new AbortController().signal;

  assert.equal(await storage.waitForActiveStream(signal), null);
  storage.beginStreamIdCapture(scopeA);
  const pendingIdentity = storage.waitForActiveStream(signal);
  visibleScope = scopeB;
  storage.settleStreamIdCapture();

  assert.equal(await pendingIdentity, null);
  assert.equal(await storage.waitForActiveStream(signal), null);
  assert.deepEqual(storage.getSubmissionScope(), scopeA);
  assert.throws(
    () => storage.setStreamId("late-stream"),
    /without a submission scope/,
  );
  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );

  storage.clear();
  assert.equal(storage.getSubmissionScope(), null);
  storage.beginStreamIdCapture(scopeB);
  storage.clear();
});

test("clear removes only the captured owner after visible scope changes", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);

  storage.beginStreamIdCapture(scopeA);
  storage.setStreamId("stream-a");
  window.sessionStorage.setItem(
    resumableChatStorageKey(scopeB),
    "unrelated-stream-b",
  );
  visibleScope = scopeB;
  storage.clear();

  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeA)),
    null,
  );
  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeB)),
    "unrelated-stream-b",
  );
});

test("canonical hydration barrier releases exactly one terminal outcome", async () => {
  const barrier = createCanonicalHydrationBarrier();
  barrier.release("ready");
  barrier.release("failed");
  assert.equal(await barrier.wait(), "ready");
});

test("automatic recovery sees only the ID captured at mount", () => {
  window.sessionStorage.clear();
  const scope = { apiUrl, threadId: threadA };
  const storage = createThreadResumableStorage(() => scope);
  storage.armRefreshRecovery();
  storage.beginStreamIdCapture(scope);
  storage.setStreamId("new-run-after-mount");

  assert.equal(storage.getStreamId(), null);
  assert.equal(storage.getActiveStreamId(), "new-run-after-mount");
  storage.clear();

  storage.beginStreamIdCapture(scope);
  storage.setStreamId("refresh-candidate");
  storage.armRefreshRecovery();
  assert.equal(storage.getStreamId(), "refresh-candidate");
  storage.clear();
});

for (const fixture of ["success", "error"] as const) {
  test(`POST header is stored and ${fixture} terminal bytes clear it`, async () => {
    window.sessionStorage.clear();
    const scope = { apiUrl, threadId: threadA };
    const storage = createThreadResumableStorage(() => scope);
    const bytes = await fixtureBytes(fixture);
    const transport = new AssistantChatTransport<PdfChatMessage>({
      api: `${apiUrl}/unused`,
      fetch: async () =>
        new Response(new Uint8Array(bytes).buffer, {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": `stream-${fixture}`,
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
      resumable: {
        isFinishEvent: isTerminalUiMessageStreamEvent,
        resumeApi: `${apiUrl}/unused-resume`,
        storage,
      },
    });

    storage.beginStreamIdCapture(scope);
    const stream = await transport.sendMessages({
      abortSignal: new AbortController().signal,
      chatId: threadA,
      messageId: undefined,
      messages: [
        {
          id: "human-1",
          parts: [{ type: "text", text: "Question" }],
          role: "user",
        },
      ],
      trigger: "submit-message",
    });
    assert.equal(storage.getStreamId(), `stream-${fixture}`);
    await drain(stream);
    assert.equal(storage.getStreamId(), null);
  });
}
