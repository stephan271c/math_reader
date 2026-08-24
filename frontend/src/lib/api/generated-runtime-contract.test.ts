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

test("current symbolic provider and model fields parse", () => {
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
