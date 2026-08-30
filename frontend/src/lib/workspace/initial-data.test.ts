import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import {
  hydrate,
  QueryClient,
  type DehydratedState,
} from "@tanstack/react-query";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThreadSummary } from "@/lib/chat/types";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  INITIAL_WORKSPACE_PREFETCH_BUDGET_MS,
  loadInitialWorkspaceQueryState,
  resolveInitialWorkspaceRequest,
} from "@/lib/workspace/initial-data";

const now = "2026-06-22T12:00:00.000Z";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): ProjectDocumentSummaryRead {
  return {
    id,
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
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

function stalledResponse(
  request: Request,
  onAbort: () => void,
): Promise<Response> {
  return new Promise((_resolve, reject) => {
    const rejectForAbort = () => {
      onAbort();
      reject(new DOMException("Aborted", "AbortError"));
    };
    if (request.signal.aborted) {
      rejectForAbort();
      return;
    }
    request.signal.addEventListener("abort", rejectForAbort, { once: true });
  });
}

async function withSafetyTimeout<T>(
  promise: Promise<T>,
  timeoutMs = 1_000,
): Promise<T> {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<T>((_resolve, reject) => {
        timeout = setTimeout(
          () => reject(new Error("Prefetch exceeded the test safety timeout.")),
          timeoutMs,
        );
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

test("initial workspace identity is derived only from project query state", () => {
  assert.deepEqual(
    resolveInitialWorkspaceRequest({
      apiUrl: "http://navigation-controlled.invalid",
      projectId: ["project-1", "project-2"],
    }),
    {
      hasProjectIdQuery: true,
      requestedProjectId: "project-1",
    },
  );
});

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
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState({
    assistantId: "assistant-a",
    projectId: "project-2",
  });
  const queryClient = hydratedClient(state);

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
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectDocuments("project-2")),
    documents,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      queryKeys.projectThreadsInfinite(
        "project-2",
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE.key,
      ),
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

test("uses internal transport while dehydrating public query keys", async (t) => {
  const internalApiUrl = "http://backend.internal:8000";
  const projects = [projectFixture("project-1")];
  const documents = [documentFixture("doc-1")];
  const threads = [threadFixture("thread-1", "project-1")];
  const origins: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    origins.push(url.origin);
    if (url.pathname === "/api/v1/projects") return Response.json(projects);
    if (url.pathname.endsWith("/documents")) {
      return Response.json({ items: documents, next_cursor: null });
    }
    if (url.pathname.endsWith("/chat/threads")) {
      return Response.json(threads);
    }
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState(
    {
      apiUrl: "http://navigation-controlled.invalid",
      projectId: "project-1",
    },
    internalApiUrl,
  );
  const queryClient = hydratedClient(state);

  assert.deepEqual(origins, [internalApiUrl, internalApiUrl, internalApiUrl]);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    documents,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      queryKeys.projectThreadsInfinite(
        "project-1",
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE.key,
      ),
    )?.pages,
    [threads],
  );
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
  installFetchMock(t, (request) => {
    requests += 1;
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "live-project",
  });

  assert.equal(requests, 0);
  assert.deepEqual(state.queries, []);
});

test("keeps a URL without a project query projects-only", async (t) => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const paths: string[] = [];
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    const path = new URL(request.url).pathname;
    assert.equal(path, "/api/v1/projects");
    paths.push(path);
    return Response.json(projects);
  });

  const state = await loadInitialWorkspaceQueryState({});
  const queryClient = hydratedClient(state);

  assert.deepEqual(paths, ["/api/v1/projects"]);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    undefined,
  );
});

test("keeps an invalid explicit project selection projects-only", async (t) => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];
  const resourcePaths: string[] = [];
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") {
      return Response.json(projects);
    }
    resourcePaths.push(path);
    assert.fail(
      `Unexpected resource request: ${request.method} ${request.url}`,
    );
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "missing-project",
  });
  const queryClient = hydratedClient(state);

  assert.deepEqual(resourcePaths, []);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    undefined,
  );
});

test("keeps a blank explicit project selection projects-only", async (t) => {
  const projects = [projectFixture("project-1")];
  const paths: string[] = [];
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    paths.push(path);
    assert.equal(path, "/api/v1/projects");
    return Response.json(projects);
  });

  const state = await loadInitialWorkspaceQueryState({ projectId: "   " });
  const queryClient = hydratedClient(state);

  assert.deepEqual(paths, ["/api/v1/projects"]);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
});

test("a stalled projects request settles at the total prefetch deadline", async (t) => {
  installFetchMock(t, (request) => stalledResponse(request, () => {}));

  const budgetMs = 60;
  const state = await withSafetyTimeout(
    loadInitialWorkspaceQueryState(
      { projectId: "project-1" },
      "http://backend.internal:8000",
      { budgetMs },
    ),
  );
  assert.deepEqual(state.queries, []);
});

test("a stalled optional query times out while successful siblings remain dehydrated", async (t) => {
  const projects = [projectFixture("project-1")];
  const threads = [threadFixture("thread-1", "project-1")];
  let documentsAborted = false;
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path.endsWith("/documents")) {
      return stalledResponse(request, () => {
        documentsAborted = true;
      });
    }
    if (path.endsWith("/chat/threads")) return Response.json(threads);
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState(
    { projectId: "project-1" },
    "http://backend.internal:8000",
    { budgetMs: 60 },
  );
  const queryClient = hydratedClient(state);

  assert.equal(documentsAborted, true);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    undefined,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      queryKeys.projectThreadsInfinite(
        "project-1",
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE.key,
      ),
    )?.pages,
    [threads],
  );
});

test("optional work uses the time remaining from one shared deadline", async (t) => {
  const projects = [projectFixture("project-1")];
  const budgetMs = 120;
  let passedFreshPerPhaseDeadline = false;
  const freshPerPhaseMarker = setTimeout(() => {
    passedFreshPerPhaseDeadline = true;
  }, 165);
  t.after(() => clearTimeout(freshPerPhaseMarker));
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") {
      return new Promise<Response>((resolve) => {
        setTimeout(() => resolve(Response.json(projects)), 75);
      });
    }
    if (path.endsWith("/documents")) {
      return stalledResponse(request, () => {});
    }
    if (path.endsWith("/chat/threads")) return Response.json([]);
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await withSafetyTimeout(
    loadInitialWorkspaceQueryState(
      { projectId: "project-1" },
      "http://backend.internal:8000",
      { budgetMs },
    ),
  );
  const queryClient = hydratedClient(state);

  assert.equal(passedFreshPerPhaseDeadline, false);
  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    undefined,
  );
});

test("caller cancellation reaches an in-flight prefetch request", async (t) => {
  const controller = new AbortController();
  let aborted = false;
  installFetchMock(t, (request) =>
    stalledResponse(request, () => {
      aborted = true;
    }),
  );

  const statePromise = loadInitialWorkspaceQueryState(
    { projectId: "project-1" },
    "http://backend.internal:8000",
    {
      budgetMs: INITIAL_WORKSPACE_PREFETCH_BUDGET_MS,
      signal: controller.signal,
    },
  );
  await new Promise<void>((resolve) => setImmediate(resolve));
  controller.abort();
  const state = await statePromise;

  assert.equal(aborted, true);
  assert.deepEqual(state.queries, []);
});

test("prefetch timing evidence has fixed outcomes and excludes transport and payload data", async (t) => {
  const internalApiUrl = "http://backend.internal:8000";
  const secretPayload = "secret-document-body";
  const projects = [projectFixture("project-1")];
  const logs: unknown[][] = [];
  const originalInfo = console.info;
  console.info = (...args: unknown[]) => {
    logs.push(args);
  };
  t.after(() => {
    console.info = originalInfo;
  });
  installFetchMock(t, (request) => {
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path.endsWith("/documents")) {
      return new Response(secretPayload, { status: 500 });
    }
    if (path.endsWith("/chat/threads")) return Response.json([]);
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  await loadInitialWorkspaceQueryState(
    { projectId: "project-1" },
    internalApiUrl,
  );

  assert.equal(logs.length, 1);
  assert.deepEqual(
    (
      logs[0]?.[0] as { queries: Array<{ name: string; outcome: string }> }
    ).queries.map(({ name, outcome }) => ({ name, outcome })),
    [
      { name: "projects", outcome: "success" },
      { name: "documents", outcome: "failure" },
      { name: "threads", outcome: "success" },
    ],
  );
  const serialized = JSON.stringify(logs);
  assert.doesNotMatch(serialized, /backend\.internal|secret-document-body/);
  assert.match(serialized, /duration_ms/);
  assert.match(serialized, /budget_ms/);
});

test("projects failure stops project resource prefetch and dehydrates no failed query", async (t) => {
  const paths: string[] = [];
  let projectsRequests = 0;
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    const path = new URL(request.url).pathname;
    assert.equal(path, "/api/v1/projects");
    paths.push(path);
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
  assert.equal(queryClient.getQueryData(queryKeys.projects()), undefined);
  assert.deepEqual(subsequentClient.getQueryData(queryKeys.projects()), [
    projectFixture("project-after-failure"),
  ]);
});

test("document prefetch failure preserves projects and successful thread history", async (t) => {
  const projects = [projectFixture("project-1")];
  const threads = [threadFixture("thread-1", "project-1")];
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path === "/api/v1/projects/project-1/documents") {
      return new Response("documents failed", { status: 500 });
    }
    if (path === "/api/v1/projects/project-1/chat/threads") {
      return Response.json(threads);
    }
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "project-1",
  });
  const queryClient = hydratedClient(state);

  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.equal(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    undefined,
  );
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(
      queryKeys.projectThreadsInfinite(
        "project-1",
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE.key,
      ),
    )?.pages,
    [threads],
  );
});

test("thread prefetch failure preserves projects and successful documents", async (t) => {
  const projects = [projectFixture("project-1")];
  const documents = [documentFixture("doc-1")];
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    const path = new URL(request.url).pathname;
    if (path === "/api/v1/projects") return Response.json(projects);
    if (path === "/api/v1/projects/project-1/documents") {
      return Response.json({ items: documents, next_cursor: null });
    }
    if (path === "/api/v1/projects/project-1/chat/threads") {
      return new Response("threads failed", { status: 500 });
    }
    assert.fail(`Unexpected request: ${request.method} ${request.url}`);
  });

  const state = await loadInitialWorkspaceQueryState({
    projectId: "project-1",
  });
  const queryClient = hydratedClient(state);

  assert.deepEqual(queryClient.getQueryData(queryKeys.projects()), projects);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    documents,
  );
  assert.equal(
    queryClient.getQueryData(
      queryKeys.projectThreadsInfinite(
        "project-1",
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE.key,
      ),
    ),
    undefined,
  );
});

test("each server load uses an isolated QueryClient", async (t) => {
  let requestNumber = 0;
  installFetchMock(t, (request) => {
    assert.equal(request.method, "GET");
    assert.equal(new URL(request.url).pathname, "/api/v1/projects");
    requestNumber += 1;
    return Response.json([projectFixture(`project-${requestNumber}`)]);
  });

  const firstState = await loadInitialWorkspaceQueryState({});
  const secondState = await loadInitialWorkspaceQueryState({});
  const firstClient = hydratedClient(firstState);
  const secondClient = hydratedClient(secondState);

  assert.deepEqual(firstClient.getQueryData(queryKeys.projects()), [
    projectFixture("project-1"),
  ]);
  assert.deepEqual(secondClient.getQueryData(queryKeys.projects()), [
    projectFixture("project-2"),
  ]);
});
