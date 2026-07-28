import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  sanitizeChatTransportResponse,
  type MathReaderRunContext,
} from "./stream-request";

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

test("submit and edit action admission require one stable user and run context", () => {
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        fallbackSettings: {},
        messages: [userMessage("message-id", "Question")],
        requestMetadata: null,
        trigger: "submit-message",
      }),
    /submission context is missing/,
  );
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        fallbackSettings: {},
        messages: [userMessage("message-id", "Edited", "   ")],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /edit target is missing/,
  );
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        fallbackSettings: {},
        messages: [userMessage("   ", "Question")],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /submission context is missing/,
  );
});

test("canonical hydration keeps stable message ancestry", () => {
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
