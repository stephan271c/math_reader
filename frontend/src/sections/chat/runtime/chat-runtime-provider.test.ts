import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  canonicalMessageRepository,
  prepareMathReaderStreamRequest,
  sanitizeChatTransportResponse,
  type MathReaderRunContext,
} from "./stream-request";

const canonicalThreadId = "15cf70a3-c6bd-44fc-b040-e8fe9e9ae6dd";
const workspaceState = {
  openDocumentIds: ["a18be030-e656-44f6-8a5f-448e9eea9e1c"],
  activeDocumentId: "a18be030-e656-44f6-8a5f-448e9eea9e1c",
  pageByDocumentId: { "a18be030-e656-44f6-8a5f-448e9eea9e1c": 4 },
};
const runContext: MathReaderRunContext = {
  settings: { agentModel: "test-model" },
  selections: [],
  workspaceState,
};

function userMessage(
  id: string,
  text: string,
  editTarget?: string,
): PdfChatMessage {
  return {
    id,
    role: "user",
    parts: [{ type: "text", text }],
    metadata: editTarget ? { edit_target_message_id: editTarget } : {},
  };
}

test("first send uses only the canonical initialized thread and final user message", () => {
  const request = prepareMathReaderStreamRequest({
    apiUrl: "http://api.test",
    canonicalThreadId,
    fallbackSettings: {},
    messages: [
      userMessage("4ef9b60c-609a-4672-8c0f-4dbf65a295b6", "Earlier"),
      userMessage("7bd07eed-ad53-428c-962d-bb7d449f73d7", "Latest"),
    ],
    regenerationContext: null,
    runContext,
    trigger: "submit-message",
  });

  assert.equal(
    request.api,
    `http://api.test/api/v1/chat/threads/${canonicalThreadId}/stream`,
  );
  assert.deepEqual(request.body, {
    id: canonicalThreadId,
    trigger: "submit-message",
    message: {
      id: "7bd07eed-ad53-428c-962d-bb7d449f73d7",
      role: "user",
      parts: [{ type: "text", text: "Latest" }],
    },
    selections: [],
    workspaceState,
    agentModel: "test-model",
  });
});

test("ordinary edit targets the original user message and omits historical selections", () => {
  const targetMessageId = "1011abbe-ec8b-42c0-8f2f-7d75625b585e";
  const edited = prepareMathReaderStreamRequest({
    apiUrl: "http://api.test",
    canonicalThreadId,
    fallbackSettings: {},
    messages: [
      userMessage(
        "a2959d2a-1993-47a1-aa28-2f0e416a6570",
        "Edited",
        targetMessageId,
      ),
    ],
    regenerationContext: null,
    runContext,
    trigger: "submit-message",
  });
  if (edited.body.trigger !== "submit-message") {
    throw new Error("Expected a submit request.");
  }
  assert.deepEqual(edited.body.action, {
    type: "edit",
    targetMessageId,
  });
  assert.equal("selections" in edited.body, false);
});

test("answered regenerate and unanswered retry carry stable canonical targets", () => {
  const userTargetId = "a2959d2a-1993-47a1-aa28-2f0e416a6570";
  const assistantTargetId = "6ef6cd80-e162-41e5-ab1e-626d7e61a709";
  const regenerated = prepareMathReaderStreamRequest({
    apiUrl: "http://api.test",
    canonicalThreadId,
    fallbackSettings: { agentProvider: "openai" },
    messages: [userMessage(userTargetId, "Question")],
    regenerationContext: { targetMessageId: assistantTargetId },
    runContext: null,
    trigger: "regenerate-message",
  });
  assert.deepEqual(regenerated.body, {
    id: canonicalThreadId,
    trigger: "regenerate-message",
    messageId: assistantTargetId,
    agentProvider: "openai",
  });

  const retried = prepareMathReaderStreamRequest({
    apiUrl: "http://api.test",
    canonicalThreadId,
    fallbackSettings: {},
    messages: [userMessage(userTargetId, "Unanswered question")],
    regenerationContext: { targetMessageId: userTargetId },
    runContext: null,
    trigger: "regenerate-message",
  });
  if (retried.body.trigger !== "regenerate-message") {
    throw new Error("Expected a regenerate request.");
  }
  assert.equal(retried.body.messageId, userTargetId);

  assert.throws(
    () =>
      prepareMathReaderStreamRequest({
        apiUrl: "http://api.test",
        canonicalThreadId,
        fallbackSettings: {},
        messages: [],
        regenerationContext: null,
        runContext: null,
        trigger: "regenerate-message",
      }),
    /regeneration target is missing/,
  );
});

test("transient local ids are rejected and canonical hydration keeps stable ancestry", () => {
  assert.throws(
    () =>
      prepareMathReaderStreamRequest({
        apiUrl: "http://api.test",
        canonicalThreadId: "__LOCALID_0",
        fallbackSettings: {},
        messages: [],
        regenerationContext: null,
        runContext: null,
        trigger: "regenerate-message",
      }),
    /initialization did not settle/,
  );

  const messages = [
    userMessage("84d037cd-53fa-4634-8eef-f946f4897c7f", "Question"),
    {
      id: "e884def5-e504-4838-b8e2-89d05f557d17",
      role: "assistant" as const,
      parts: [{ type: "text" as const, text: "Answer" }],
      metadata: {},
    },
  ];
  const repository = canonicalMessageRepository(messages);
  assert.equal(repository.headId, messages[1].id);
  assert.deepEqual(
    repository.messages.map(({ parentId, message }) => [parentId, message.id]),
    [
      [null, messages[0].id],
      [messages[0].id, messages[1].id],
    ],
  );
});

test("transport failures expose only the public application error message", async () => {
  const response = await sanitizeChatTransportResponse(
    Response.json(
      {
        error: {
          code: "checkpoint_unavailable",
          details: {
            canonical_checkpoint: { secret: "must-not-render" },
            provider: "private-provider",
            stack: "private stack",
          },
          message: "That checkpoint is no longer available.",
          request_id: "private-request-id",
        },
      },
      {
        headers: { "content-encoding": "gzip", "content-length": "999" },
        status: 409,
      },
    ),
  );

  assert.equal(response.status, 409);
  assert.equal(
    await response.text(),
    "That checkpoint is no longer available.",
  );
  assert.equal(response.headers.get("content-encoding"), null);
  assert.equal(response.headers.get("content-length"), null);
});

test("non-application transport failures use a bounded generic message", async () => {
  const response = await sanitizeChatTransportResponse(
    new Response("provider stack and prompt", { status: 502 }),
  );

  assert.equal(response.status, 502);
  assert.equal(await response.text(), "The assistant request failed.");
});
