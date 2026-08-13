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
    credentialId: "credential-test",
    modelId: "model-test",
    providerId: "provider-test",
  },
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

test("submit and edit action admission require text and run context", () => {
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
        messages: [userMessage("message-id", "   ")],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    /message text is blank/,
  );
  assert.doesNotThrow(() =>
    buildMathReaderStreamAction({
      fallbackSettings: {},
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
        fallbackSettings: {},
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
        fallbackSettings: {},
        messages: [userMessage("message-id", atLimit, editTarget)],
        requestMetadata: { custom: { mathReader: runContext } },
        trigger: "submit-message",
      }),
    );
    assert.throws(
      () =>
        buildMathReaderStreamAction({
          fallbackSettings: {},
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

test("request serialization never includes deprecated browser-owned routes", () => {
  const request = prepareMathReaderStreamRequest({
    action: {
      kind: "regenerate",
      settings: {
        agentApiKey: "   ",
        agentBaseUrl: null,
        agentModel: " model-name ",
        agentProvider: "\tprovider\n",
        agentReasoningEffort: "high",
      },
      targetMessageId: "assistant-id",
    },
    apiUrl: "http://api.test",
    canonicalThreadId: canonicalThreadId("thread-id"),
  });

  assert.deepEqual(request.body, {
    command: "regenerate",
    targetMessageId: "assistant-id",
  });
});

test("selected registry routes are serialized without credential secrets", () => {
  const route = {
    credentialId: "credential-test",
    modelId: "model-test",
    providerId: "provider-test",
  };
  for (const action of [
    {
      kind: "submit" as const,
      modelRoute: route,
      selections: [],
      text: "Question",
      workspaceState,
    },
    {
      kind: "edit" as const,
      modelRoute: route,
      targetMessageId: "human-id",
      text: "Edited",
      workspaceState,
    },
    {
      kind: "regenerate" as const,
      modelRoute: route,
      targetMessageId: "assistant-id",
    },
  ]) {
    const request = prepareMathReaderStreamRequest({
      action,
      apiUrl: "http://api.test",
      canonicalThreadId: canonicalThreadId("thread-id"),
    });
    assert.deepEqual(request.body.modelRoute, route);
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
