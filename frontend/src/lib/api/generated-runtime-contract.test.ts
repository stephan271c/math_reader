import assert from "node:assert/strict";
import test from "node:test";
import type { z } from "zod";

import type {
  ChatHistoryPageRead,
  ChatStreamRequest,
  DocumentAnnotationTransferItem,
  PublicStatementMentionAnnotationsData,
} from "@/lib/api-client/types.gen";
import {
  zChatHistoryPageRead,
  zChatStreamRequest,
  zDocumentAnnotationTransferItem,
  zHealthResponse,
  zProjectRead,
  zPublicStatementMentionAnnotationsData,
} from "@/lib/api-client/zod.gen";

type Assert<Condition extends true> = Condition;
type Extends<Actual, Expected> = Actual extends Expected ? true : false;

type _ChatHistoryRuntimeMatchesGenerated = [
  Assert<Extends<z.output<typeof zChatHistoryPageRead>, ChatHistoryPageRead>>,
  Assert<Extends<ChatHistoryPageRead, z.output<typeof zChatHistoryPageRead>>>,
];
type _ChatStreamRuntimeMatchesGenerated = [
  Assert<Extends<z.output<typeof zChatStreamRequest>, ChatStreamRequest>>,
  Assert<Extends<ChatStreamRequest, z.output<typeof zChatStreamRequest>>>,
];
type _DocumentAnnotationRuntimeMatchesGenerated = [
  Assert<
    Extends<
      z.output<typeof zDocumentAnnotationTransferItem>,
      DocumentAnnotationTransferItem
    >
  >,
  Assert<
    Extends<
      DocumentAnnotationTransferItem,
      z.output<typeof zDocumentAnnotationTransferItem>
    >
  >,
];
type _StatementMentionsRuntimeMatchesGenerated = [
  Assert<
    Extends<
      z.output<typeof zPublicStatementMentionAnnotationsData>,
      PublicStatementMentionAnnotationsData
    >
  >,
  Assert<
    Extends<
      PublicStatementMentionAnnotationsData,
      z.output<typeof zPublicStatementMentionAnnotationsData>
    >
  >,
];

const currentHistoryPage = {
  canonical_revision: 1,
  has_more: false,
  messages: [
    {
      id: "00000000-0000-4000-8000-000000000001",
      parts: [{ state: "done", text: "Current answer", type: "text" }],
      role: "ai",
    },
  ],
  next_cursor: null,
} as const;

test("closed generated history rejects removed routing and authority fields", () => {
  for (const legacyFields of [
    { model_id: "00000000-0000-4000-8000-000000000002" },
    {
      frozen_route: {
        adapter_family: "openai",
        base_url: "https://legacy.example/v1",
      },
    },
    { task_authority: "registry" },
    { environment_mode: true },
  ]) {
    const legacyMessage = {
      ...currentHistoryPage.messages[0],
      ...legacyFields,
    };
    assert.equal(
      zChatHistoryPageRead.safeParse({
        ...currentHistoryPage,
        messages: [legacyMessage],
      }).success,
      false,
    );
  }
});

test("current symbolic provider and model fields parse while legacy chat fields fail", () => {
  const currentRequest = {
    command: "submit",
    modelRoute: {
      providerSlug: "openai",
      remoteModelId: "gpt-5.2",
    },
    selections: [],
    text: "Explain the result",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  } as const;

  const parsed = zChatStreamRequest.parse(currentRequest);
  assert.deepEqual(parsed.modelRoute, currentRequest.modelRoute);

  for (const legacyFields of [
    { modelId: "00000000-0000-4000-8000-000000000002" },
    { frozenRoute: { adapterFamily: "openai" } },
    { taskAuthority: "environment" },
    { environmentMode: true },
  ]) {
    assert.equal(
      zChatStreamRequest.safeParse({ ...currentRequest, ...legacyFields })
        .success,
      false,
    );
  }

  assert.equal(
    zChatStreamRequest.safeParse({
      ...currentRequest,
      modelRoute: {
        modelId: "00000000-0000-4000-8000-000000000002",
      },
    }).success,
    false,
  );
});

test("intentionally open objects and maps retain their generated behavior", () => {
  assert.deepEqual(zHealthResponse.parse({ database: "ok", queue: "ready" }), {
    database: "ok",
    queue: "ready",
  });

  const annotation = {
    color: "#ffcc00",
    custom_plugin_payload: { revision: 3 },
  };
  const transfer = zDocumentAnnotationTransferItem.parse({ annotation });
  assert.deepEqual(transfer.annotation, annotation);

  const project = zProjectRead.parse({
    id: "00000000-0000-4000-8000-000000000003",
    name: "OpenAPI object without additionalProperties",
    server_extension: true,
  });
  assert.deepEqual(project, {
    id: "00000000-0000-4000-8000-000000000003",
    name: "OpenAPI object without additionalProperties",
  });
});
