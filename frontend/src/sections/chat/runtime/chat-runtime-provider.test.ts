import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  CHAT_HUMAN_MESSAGE_MAX_LENGTH,
  isChatHumanMessageOverLimit,
  prepareMathReaderStreamRequest,
  sanitizeChatTransportResponse,
  type MathReaderRunContext,
} from "./stream-request";

const workspaceState = {
  openDocumentIds: ["a18be030-e656-44f6-8a5f-448e9eea9e1c"],
  activeDocumentId: "a18be030-e656-44f6-8a5f-448e9eea9e1c",
  pageByDocumentId: { "a18be030-e656-44f6-8a5f-448e9eea9e1c": 4 },
};
const runContext: MathReaderRunContext = {
  modelRoute: {
    providerSlug: "provider-test",
    remoteModelId: "model-test-remote",
  },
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

test("submit and edit action admission require text and run context", () => {
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        messages: [userMessage("message-id", "Question")],
        requestMetadata: null,
        trigger: "submit-message",
      }),
    /submission context is missing/,
  );
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        messages: [userMessage("message-id", "Edited", "   ")],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /edit target is missing/,
  );
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        messages: [userMessage("message-id", "   ")],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /message text is blank/,
  );
  assert.doesNotThrow(() =>
    buildMathReaderStreamAction({
      messages: [
        userMessage("message-id", "x".repeat(CHAT_HUMAN_MESSAGE_MAX_LENGTH)),
      ],
      requestMetadata: { custom: { mathReader: runContext } },
      trigger: "submit-message",
    }),
  );
  assert.throws(
    () =>
      buildMathReaderStreamAction({
        messages: [
          userMessage(
            "message-id",
            "x".repeat(CHAT_HUMAN_MESSAGE_MAX_LENGTH + 1),
          ),
        ],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /exceeds 20000 characters/,
  );
});

test("submit and edit share the 20,000 Unicode code-point boundary", () => {
  const atLimit = "😀".repeat(CHAT_HUMAN_MESSAGE_MAX_LENGTH);
  const overLimit = `${atLimit}😀`;

  for (const editTarget of [undefined, "canonical-human-id"]) {
    assert.doesNotThrow(() =>
      buildMathReaderStreamAction({
        messages: [userMessage("message-id", atLimit, editTarget)],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    );
    assert.throws(
      () =>
        buildMathReaderStreamAction({
          messages: [userMessage("message-id", overLimit, editTarget)],
          requestMetadata: { custom: { mathReader: runContext } },
          trigger: "submit-message",
        }),
      /exceeds 20000 characters/,
    );
  }

  assert.equal(isChatHumanMessageOverLimit(atLimit), false);
  assert.equal(isChatHumanMessageOverLimit(overLimit), true);
});

test("attachment-only submit transmits the exact quotation and saved comment without prompt prose", () => {
  const annotation = {
    id: "annotation-1",
    source_message_id: "11111111-1111-4111-8111-111111111111",
    source_role: "assistant" as const,
    selected_text: "Repeated quotation 😀",
    locator: { body_index: 3, start: 40, end: 61 },
    comment: "Literal <comment>\nExplain this.",
  };
  const request = prepareMathReaderStreamRequest({
    apiUrl: "http://api.test",
    canonicalThreadId: canonicalThreadId("thread-id"),
    action: buildMathReaderStreamAction({
      messages: [userMessage("local-human", "")],
      requestMetadata: {
        custom: {
          mathReader: { ...runContext, chatAnnotations: [annotation] },
        },
      },
      trigger: "submit-message",
    }),
  });
  assert.equal(request.body.command, "submit");
  if (request.body.command !== "submit") throw new Error("Expected submission");
  assert.equal(request.body.text, "");
  assert.deepEqual(request.body.chat_annotations, [annotation]);
  assert.deepEqual(request.body.selections, []);
});

test("empty edit preserves the original human attachments without substituting current drafts", () => {
  const annotation = {
    id: "original",
    source_message_id: "11111111-1111-4111-8111-111111111111",
    source_role: "assistant" as const,
    selected_text: "Original quotation",
    locator: { body_index: 0, start: 0, end: 18 },
  };
  const edited = userMessage("local-edit", "", "canonical-human");
  edited.metadata = { ...edited.metadata, chat_annotations: [annotation] };
  const action = buildMathReaderStreamAction({
    messages: [edited],
    requestMetadata: { custom: { mathReader: runContext } },
    trigger: "submit-message",
  });
  assert.equal(action.kind, "edit");
  assert.equal("chatAnnotations" in action, false);
});

test("selected registry routes are serialized without credential secrets", () => {
  const route = {
    providerSlug: "provider-test",
    remoteModelId: "model-test-remote",
  };
  for (const action of [
    {
      kind: "submit" as const,
      modelRoute: route,
      reasoningEffort: "high" as const,
      selections: [],
      text: "Question",
      workspaceState,
    },
    {
      kind: "edit" as const,
      modelRoute: route,
      reasoningEffort: "high" as const,
      targetMessageId: "human-id",
      text: "Edited",
      workspaceState,
    },
    {
      kind: "regenerate" as const,
      modelRoute: route,
      reasoningEffort: "high" as const,
      targetMessageId: "assistant-id",
    },
  ]) {
    const request = prepareMathReaderStreamRequest({
      action,
      apiUrl: "http://api.test",
      canonicalThreadId: canonicalThreadId("thread-id"),
    });
    assert.deepEqual(request.body.modelRoute, route);
    assert.equal(request.body.reasoningEffort, "high");
    assert.equal("apiKey" in request.body, false);
  }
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
