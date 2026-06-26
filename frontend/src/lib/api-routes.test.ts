import test from "node:test";
import assert from "node:assert/strict";

import {
  apiRoutes,
  buildApiPath,
  buildDocumentPdfUrl,
  buildEditChatMessageStreamUrl,
  buildRerunChatMessageStreamUrl,
  buildStreamChatRunUrl,
  type ApiRoutePathParams,
} from "./api-routes";
import type { GetDocumentStatementDetailData } from "./api-client/types.gen";
import { matchApiRoute } from "../../tests/fixtures/api-routes";
import type { MockApiContext } from "../../tests/fixtures/api-core";

type Assert<T extends true> = T;
type Equal<TActual, TExpected> = [TActual] extends [TExpected]
  ? [TExpected] extends [TActual]
    ? true
    : false
  : false;

type _StatementRouteOwnsGeneratedPathParams = Assert<
  Equal<
    keyof typeof apiRoutes.getDocumentStatementDetail.pathParams,
    keyof GetDocumentStatementDetailData["path"]
  >
>;

type _StatementFixtureParamsUseCamelCaseMapValues = Assert<
  Equal<
    ApiRoutePathParams<typeof apiRoutes.getDocumentStatementDetail>,
    { documentId: string; statementIndex: string }
  >
>;

function mockContext(method: string, path: string): MockApiContext {
  return {
    method,
    path,
    request: {} as MockApiContext["request"],
    route: {} as MockApiContext["route"],
    url: new URL(`http://localhost:8000${path}`),
  };
}

test("fixture matcher extracts route-specific camelCase path params", () => {
  const match = matchApiRoute(
    mockContext("GET", "/api/v1/documents/doc-1/statements/4"),
    apiRoutes.getDocumentStatementDetail,
  );

  assert.deepEqual(match, {
    documentId: "doc-1",
    statementIndex: "4",
  });
});

test("fixture matcher keeps method ownership explicit for shared paths", () => {
  assert.equal(
    apiRoutes.listProjectChatThreads.url,
    apiRoutes.createProjectChatThread.url,
  );
  assert.equal(apiRoutes.listProjectChatThreads.method, "GET");
  assert.equal(apiRoutes.createProjectChatThread.method, "POST");

  const path = buildApiPath(apiRoutes.listProjectChatThreads, {
    project_id: "project-1",
  });

  assert.deepEqual(
    matchApiRoute(mockContext("GET", path), apiRoutes.listProjectChatThreads),
    { projectId: "project-1" },
  );
  assert.equal(
    matchApiRoute(mockContext("GET", path), apiRoutes.createProjectChatThread),
    null,
  );
  assert.deepEqual(
    matchApiRoute(mockContext("POST", path), apiRoutes.createProjectChatThread),
    { projectId: "project-1" },
  );
});

test("chat stream route builders produce contract URLs", () => {
  assert.equal(
    buildStreamChatRunUrl("http://api.test", { thread_id: "thread-1" }),
    "http://api.test/api/v1/chat/threads/thread-1/runs/stream",
  );
  assert.equal(
    buildRerunChatMessageStreamUrl("http://api.test", {
      assistant_message_id: "assistant-1",
      thread_id: "thread-1",
    }),
    "http://api.test/api/v1/chat/threads/thread-1/messages/assistant-1/rerun/stream",
  );
  assert.equal(
    buildEditChatMessageStreamUrl("http://api.test", {
      human_message_id: "human-1",
      thread_id: "thread-1",
    }),
    "http://api.test/api/v1/chat/threads/thread-1/messages/human-1/edit/stream",
  );
});

test("document PDF route builder produces an encoded contract URL", () => {
  assert.equal(
    buildDocumentPdfUrl("http://api.test", {
      document_id: "123e4567-e89b-12d3-a456-426614174000",
    }),
    "http://api.test/api/v1/documents/123e4567-e89b-12d3-a456-426614174000/pdf",
  );
  assert.equal(
    buildDocumentPdfUrl("http://api.test", {
      document_id: "doc/../metadata",
    }),
    "http://api.test/api/v1/documents/doc%2F..%2Fmetadata/pdf",
  );
});
