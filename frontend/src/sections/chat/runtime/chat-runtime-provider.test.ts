import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  buildMathReaderStreamAction,
  canonicalHistoryTailCursor,
  chatAnchorMutationScope,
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

test("clean settlement cursors address the canonical replacement boundary", () => {
  const historicalHuman = userMessage("local-history-id", "Question");
  historicalHuman.metadata = {
    backend_message_id: "canonical-human-id",
  };
  const submitted = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("new-human-id", "Follow-up")],
    requestMetadata: { custom: { mathReader: runContext } },
    trigger: "submit-message",
  });
  const edited = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("local-edit-id", "Edited", "canonical-human-id")],
    requestMetadata: { custom: { mathReader: runContext } },
    trigger: "submit-message",
  });
  const regenerated = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [historicalHuman],
    requestMetadata: {
      custom: {
        mathReaderRegeneration: { targetMessageId: "old-assistant-id" },
      },
    },
    trigger: "regenerate-message",
  });

  assert.deepEqual(canonicalHistoryTailCursor(submitted, []), {
    fromMessageId: "new-human-id",
    requireExistingMessage: false,
  });
  assert.deepEqual(canonicalHistoryTailCursor(edited, []), {
    fromMessageId: "canonical-human-id",
    requireExistingMessage: true,
  });
  assert.deepEqual(canonicalHistoryTailCursor(regenerated, [historicalHuman]), {
    fromMessageId: "canonical-human-id",
    requireExistingMessage: true,
  });
});

test("actions expose their exact chat-anchor mutation scope", () => {
  const selectionFreeSubmit = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("selection-free-human-id", "Question")],
    requestMetadata: { custom: { mathReader: runContext } },
    trigger: "submit-message",
  });
  const selectedSubmit = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("new-human-id", "Question")],
    requestMetadata: {
      custom: {
        mathReader: {
          ...runContext,
          selections: [
            { document_id: "doc-1", pages: [], text: "First" },
            { document_id: "doc-2", pages: [], text: "Second" },
            { document_id: "doc-1", pages: [], text: "Duplicate document" },
          ],
        },
      },
    },
    trigger: "submit-message",
  });
  const edited = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("local-edit-id", "Edited", "human-1")],
    requestMetadata: { custom: { mathReader: runContext } },
    trigger: "submit-message",
  });
  const regenerated = buildMathReaderStreamAction({
    fallbackSettings: {},
    messages: [userMessage("human-1", "Question")],
    requestMetadata: {
      custom: { mathReaderRegeneration: { targetMessageId: "assistant-1" } },
    },
    trigger: "regenerate-message",
  });

  assert.deepEqual(chatAnchorMutationScope(selectedSubmit), {
    documentIds: ["doc-1", "doc-2"],
    kind: "exact",
  });
  assert.deepEqual(chatAnchorMutationScope(selectionFreeSubmit), {
    documentIds: [],
    kind: "exact",
  });
  assert.deepEqual(chatAnchorMutationScope(edited), {
    documentIds: [],
    kind: "exact",
  });
  assert.deepEqual(chatAnchorMutationScope(regenerated), {
    documentIds: [],
    kind: "exact",
  });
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
