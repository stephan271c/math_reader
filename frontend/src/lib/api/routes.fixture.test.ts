import test from "node:test";
import assert from "node:assert/strict";

import type { GetDocumentStatementDetailData } from "@/lib/api-client/types.gen";
import {
  apiRoutes,
  buildApiPath,
  matchApiRoute,
  type ApiRoutePathParams,
} from "../../../tests/fixtures/api-routes";
import type { MockApiContext } from "../../../tests/fixtures/api-core";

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

test("fixture matcher keeps thread list and ensure routes explicit", () => {
  assert.equal(apiRoutes.listProjectChatThreads.method, "GET");
  assert.equal(apiRoutes.ensureProjectChatThread.method, "PUT");

  const path = buildApiPath(apiRoutes.listProjectChatThreads, {
    project_id: "project-1",
  });

  assert.deepEqual(
    matchApiRoute(mockContext("GET", path), apiRoutes.listProjectChatThreads),
    { projectId: "project-1" },
  );
  assert.equal(
    matchApiRoute(mockContext("GET", path), apiRoutes.ensureProjectChatThread),
    null,
  );
  const ensurePath = buildApiPath(apiRoutes.ensureProjectChatThread, {
    project_id: "project-1",
    thread_id: "thread-1",
  });
  assert.deepEqual(
    matchApiRoute(
      mockContext("PUT", ensurePath),
      apiRoutes.ensureProjectChatThread,
    ),
    { projectId: "project-1", threadId: "thread-1" },
  );
});

test("fixture matcher keeps exact resume and thread-owned Stop distinct", () => {
  const resumePath = buildApiPath(apiRoutes.resumeChatResponseStream, {
    thread_id: "thread-1",
    stream_id: "stream-1",
  });
  const stopPath = buildApiPath(apiRoutes.stopActiveChatResponseStream, {
    thread_id: "thread-1",
  });

  assert.deepEqual(
    matchApiRoute(
      mockContext("GET", resumePath),
      apiRoutes.resumeChatResponseStream,
    ),
    { threadId: "thread-1", streamId: "stream-1" },
  );
  assert.equal(
    matchApiRoute(
      mockContext("GET", stopPath),
      apiRoutes.stopActiveChatResponseStream,
    ),
    null,
  );
  assert.deepEqual(
    matchApiRoute(
      mockContext("DELETE", stopPath),
      apiRoutes.stopActiveChatResponseStream,
    ),
    { threadId: "thread-1" },
  );
});
