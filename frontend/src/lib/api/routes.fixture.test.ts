import test from "node:test";
import assert from "node:assert/strict";

import type { GetDocumentStatementCitationTargetData } from "@/lib/api-client/types.gen";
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
    keyof typeof apiRoutes.getDocumentStatementCitationTarget.pathParams,
    keyof GetDocumentStatementCitationTargetData["path"]
  >
>;

type _StatementFixtureParamsUseCamelCaseMapValues = Assert<
  Equal<
    ApiRoutePathParams<typeof apiRoutes.getDocumentStatementCitationTarget>,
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
    mockContext("GET", "/api/v1/documents/doc-1/statements/4/citation-target"),
    apiRoutes.getDocumentStatementCitationTarget,
  );

  assert.deepEqual(match, {
    documentId: "doc-1",
    statementIndex: "4",
  });
});

test("fixture matcher distinguishes thread list and create by method", () => {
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
  const createPath = buildApiPath(apiRoutes.createProjectChatThread, {
    project_id: "project-1",
  });
  assert.deepEqual(
    matchApiRoute(
      mockContext("POST", createPath),
      apiRoutes.createProjectChatThread,
    ),
    { projectId: "project-1" },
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
