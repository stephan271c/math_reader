import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import {
  hydrate,
  QueryClient,
  type DehydratedState,
} from "@tanstack/react-query";

import type { ProjectDocumentSummaryRead, ProjectRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { DEFAULT_API_URL } from "@/lib/chat/config";
import type { ChatThreadSummary } from "@/lib/chat/types";
import {
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { loadInitialWorkspaceQueryState } from "@/lib/workspace/initial-data";

const now = "2026-06-22T12:00:00.000Z";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): ProjectDocumentSummaryRead {
  return {
    id,
    status: "indexed",
    title: `${id}.pdf`,
  };
}

function threadFixture(id: string, projectId: string): ChatThreadSummary {
  return {
    id: canonicalThreadId(id),
    project_id: projectId,
    title: id,
    updated_at: now,
  };
}

function hydratedClient(state: DehydratedState): QueryClient {
  const queryClient = new QueryClient();
  hydrate(queryClient, state);
  return queryClient;
}

function installFetchMock(
  t: TestContext,
  handler: (request: Request) => Response | Promise<Response>,
): void {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) =>
    handler(input instanceof Request ? input : new Request(input, init));
}

test("prefetches explicit project resources in projects-first order with no-store requests", async (t) => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const documents = [documentFixture("doc-1")];
  const threads = [threadFixture("thread-1", "project-2")];
  const calls: string[] = [];
  let projectsCompleted = false;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    calls.push(`${url.pathname}:${url.search}:${request.cache}`);
    if (url.pathname === "/api/v1/projects") {
      projectsCompleted = true;
      return Response.json(projects);
    }
    assert.equal(projectsCompleted, true);
    if (url.pathname.endsWith("/documents")) {
      return Response.json({ items: documents, next_cursor: null });
    }
    if (url.pathname.endsWith("/chat/threads")) {
      return Response.json(threads);
    }
    return new Response("Unexpected request", { status: 500 });
  });

  const state = await loadInitialWorkspaceQueryState({
    apiUrl: DEFAULT_API_URL,
    assistantId: "assistant-a",
    projectId: "project-2",
  });
  const queryClient = hydratedClient(state);

  console.error("DEBUG PF: calls=", JSON.stringify(calls));
  assert.equal(calls[0], "/api/v1/projects::no-store");
  assert.equal(calls.length, 3);
  assert.ok(
    calls.some((call) =>
      /^\/api\/v1\/projects\/project-2\/documents:\?(?=.*limit=50).*:no-store$/.test(
        call,
      ),
    ),
  );
  assert.ok(
    calls.some((call) =>
      /^\/api\/v1\/projects\/project-2\/chat\/threads:\?(?=.*offset=0)(?=.*limit=51).*:no-store$/.test(
        call,
      ),
    ),
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    projects,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-2"),
    ),
    documents,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      selectedProjectThreadHistoryInfiniteKey(DEFAULT_API_URL, "project-2"),
    ),
    {
      pageParams: [
        {
          limit:
            SELECTED_PROJECT_THREAD_HISTORY_PROFILE.pagination.initialLimit,
          offset: 0,
        },
      ],
      pages: [threads],
    },
  );
});

test("rejects untrusted custom API URLs without issuing a server request", async (t) => {
  let requests = 0;
  installFetchMock(t, () => {
    requests += 1;
    return Response.json([]);
  });

  const state = await loadInitialWorkspaceQueryState({
    apiUrl: "http://custom-api.test",
  });

  assert.equal(requests, 0);
  assert.deepEqual(state.queries, []);
});

test("keeps E2E server hydration empty for browser-owned API mocks", async (t) => {
  const previousE2E = process.env.NEXT_PUBLIC_E2E;
  let requests = 0;
  process.env.NEXT_PUBLIC_E2E = "1";
  t.after(() => {
    if (previousE2E === undefined) {
      delete process.env.NEXT_PUBLIC_E2E;
    } else {
      process.env.NEXT_PUBLIC_E2E = previousE2E;
    }
  });
  installFetchMock(t, () => {
    requests += 1;
    return Response.json([projectFixture("live-project")]);
  });

  const state = await loadInitialWorkspaceQueryState({
    apiUrl: DEFAULT_API_URL,
    projectId: "live-project",
  });

  assert.equal(requests, 0);
  assert.deepEqual(state.queries, []);
});

test("allows explicitly allowlisted API URL origins", async (t) => {
  const previousAllowlist = process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST;
  const apiUrl = "http://allowed-api.test";
  const projects = [projectFixture("project-1")];
  process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST = apiUrl;
  t.after(() => {
    if (previousAllowlist === undefined) {
      delete process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST;
    } else {
      process.env.INITIAL_WORKSPACE_API_URL_ALLOWLIST = previousAllowlist;
    }
  });
  installFetchMock(t, () => Response.json(projects));

  const state = await loadInitialWorkspaceQueryState({ apiUrl });
  const queryClient = hydratedClient(state);

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(apiUrl)),
    projects,
  );
});

test("keeps a URL without a project query projects-only", async (t) => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const paths: string[] = [];
  installFetchMock(t, (request) => {
    paths.push(new URL(request.url).pathname);
    return Response.json(projects);
  });

  const state = await loadInitialWorkspaceQueryState({});
  const queryClient = hydratedClient(state);

  assert.deepEqual(paths, ["/api/v1/projects"]);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    projects,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    ),
    undefined,
  );
});

test("normalizes an invalid explicit project before resource prefetch", async (t) => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const resourcePaths: string[] = [];
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") {
      return Response.json(projects);
    }
    resourcePaths.push(path);
    return Response.json([]);
  });

  await loadInitialWorkspaceQueryState({ projectId: "missing-project" });

  assert.deepEqual(resourcePaths.sort(), [
    "/api/v1/projects/project-1/chat/threads",
    "/api/v1/projects/project-1/documents",
  ]);
});

test("projects failure stops project resource prefetch and dehydrates no failed query", async (t) => {
  const paths: string[] = [];
  let projectsRequests = 0;
  installFetchMock(t, (request) => {
    paths.push(new URL(request.url).pathname);
    projectsRequests += 1;
    return projectsRequests === 1
      ? new Response("projects failed", { status: 500 })
      : Response.json([projectFixture("project-after-failure")]);
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "project-1",
  });
  const queryClient = hydratedClient(state);
  const subsequentState = await loadInitialWorkspaceQueryState({});
  const subsequentClient = hydratedClient(subsequentState);

  assert.deepEqual(paths, ["/api/v1/projects", "/api/v1/projects"]);
  assert.deepEqual(state.queries, []);
  assert.equal(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    undefined,
  );
  assert.deepEqual(
    subsequentClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    [projectFixture("project-after-failure")],
  );
});

test("document prefetch failure preserves projects and successful thread history", async (t) => {
  const projects = [projectFixture("project-1")];
  const threads = [threadFixture("thread-1", "project-1")];
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path.endsWith("/documents")) {
      return new Response("documents failed", { status: 500 });
    }
    return Response.json(threads);
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "project-1",
  });
  const queryClient = hydratedClient(state);

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    projects,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    ),
    undefined,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      selectedProjectThreadHistoryInfiniteKey(DEFAULT_API_URL, "project-1"),
    )?.pages,
    [threads],
  );
});

test("thread prefetch failure preserves projects and successful documents", async (t) => {
  const projects = [projectFixture("project-1")];
  const documents = [documentFixture("doc-1")];
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path.endsWith("/documents"))
      return Response.json({ items: documents, next_cursor: null });
    return new Response("threads failed", { status: 500 });
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "project-1",
  });
  const queryClient = hydratedClient(state);

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    projects,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocuments(DEFAULT_API_URL, "project-1"),
    ),
    documents,
  );
  assert.equal(
    queryClient.getQueryData(
      selectedProjectThreadHistoryInfiniteKey(DEFAULT_API_URL, "project-1"),
    ),
    undefined,
  );
});

test("each server load uses an isolated QueryClient", async (t) => {
  let requestNumber = 0;
  installFetchMock(t, () => {
    requestNumber += 1;
    return Response.json([projectFixture(`project-${requestNumber}`)]);
  });

  const firstState = await loadInitialWorkspaceQueryState({});
  const secondState = await loadInitialWorkspaceQueryState({});
  const firstClient = hydratedClient(firstState);
  const secondClient = hydratedClient(secondState);

  assert.deepEqual(
    firstClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    [projectFixture("project-1")],
  );
  assert.deepEqual(
    secondClient.getQueryData(queryKeys.projects(DEFAULT_API_URL)),
    [projectFixture("project-2")],
  );
});
