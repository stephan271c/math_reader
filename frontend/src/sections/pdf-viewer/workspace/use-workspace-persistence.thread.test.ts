import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type { ChatThread } from "@/lib/chat-types";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { queryKeys } from "@/lib/query-keys";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { useWorkspacePersistence } from "./use-workspace-persistence";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const HYDRATION_SCOPE_KEY = `${API_URL}:${PROJECT_ID}:${THREAD_ID}`;

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function QueryHarness({
  children,
  queryClient = createTestQueryClient(),
}: {
  children?: ReactNode;
  queryClient?: QueryClient;
}) {
  return createElement(QueryClientProvider, { client: queryClient }, children);
}

function PersistenceHarness({
  currentPageByDocument,
  isWorkspaceHydrated = true,
  onThreadWorkspacePatchError,
  projectDocuments = [documentFixture("backend-doc")],
  seededThreadWorkspacePayload = null,
  viewerState,
}: {
  currentPageByDocument: Record<string, number>;
  isWorkspaceHydrated?: boolean;
  onThreadWorkspacePatchError?: Parameters<
    typeof useWorkspacePersistence
  >[0]["onThreadWorkspacePatchError"];
  projectDocuments?: ReturnType<typeof documentFixture>[];
  seededThreadWorkspacePayload?: Parameters<
    typeof useWorkspacePersistence
  >[0]["seededThreadWorkspacePayload"];
  viewerState: ViewerState;
}) {
  useWorkspacePersistence({
    apiUrl: API_URL,
    currentPageByDocument,
    hydrationScopeKey: HYDRATION_SCOPE_KEY,
    isWorkspaceHydrated,
    onThreadWorkspacePatchError,
    projectDocuments,
    projectId: PROJECT_ID,
    seededThreadWorkspacePayload,
    threadId: THREAD_ID,
    viewerIdentity: createViewerIdentityTestResolver({
      getLocalUploadBackendDocumentIds: () => ({}),
      getViewerState: () => viewerState,
    }),
    viewerState,
  });
  return null;
}

function viewerStateWithLocalUpload(): ViewerState {
  return {
    activeDocumentId: "local-viewer-doc",
    openDocumentIds: ["local-viewer-doc", "backend-doc"],
    documents: {
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        viewerId: "local-viewer-doc",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

function payloadFromPage(page: number) {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": page },
  };
}

function chatThreadFixture(
  workspaceState: ChatThread["workspaceState"],
): ChatThread {
  return {
    created_at: "2026-01-01T00:00:00.000Z",
    id: THREAD_ID,
    preview: THREAD_ID,
    project_id: PROJECT_ID,
    title: THREAD_ID,
    updated_at: "2026-01-01T00:00:00.000Z",
    workspaceState,
  };
}

function createWorkspacePatchErrorResponse({
  code,
  status,
}: {
  code: string;
  status: number;
}) {
  return new Response(
    JSON.stringify({
      error: {
        code,
        details: {},
        message: "Workspace patch rejected.",
        request_id: `req-${status}`,
      },
    }),
    { headers: { "content-type": "application/json" }, status },
  );
}

test("thread workspace persistence skips an already seeded new-thread payload", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return Response.json({
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    });
  };

  const viewerState: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  render(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 2,
        },
        seededThreadWorkspacePayload: {
          payload: {
            activeDocumentId: "backend-doc",
            openDocumentIds: ["backend-doc"],
            pageByDocumentId: { "backend-doc": 2 },
          },
          scopeKey: "http://api.test:project-1:thread-1",
        },
        viewerState,
      }),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.deepEqual(requests, []);
});

test("thread workspace persistence debounces page changes and skips local-only viewer IDs", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const requests: unknown[] = [];
  const staleWorkspaceState = {
    activeDocumentId: "stale-doc",
    openDocumentIds: ["stale-doc"],
    pageByDocumentId: { "stale-doc": 1 },
    schemaVersion: 1 as const,
  };
  const listKey = queryKeys.projectThreads(API_URL, PROJECT_ID);
  const infiniteKey = selectedProjectThreadHistoryInfiniteKey(
    API_URL,
    PROJECT_ID,
  );
  const cachedList = [chatThreadFixture(staleWorkspaceState)];
  const cachedInfinite = selectedProjectThreadHistoryInfiniteData(cachedList);
  queryClient.setQueryData(
    queryKeys.chatThread(API_URL, THREAD_ID),
    chatThreadFixture(staleWorkspaceState),
  );
  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return Response.json({
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 3 },
      schemaVersion: 1,
    });
  };

  const viewerState = viewerStateWithLocalUpload();
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        viewerState,
      }),
    ),
  );

  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 2,
          "local-viewer-doc": 11,
        },
        viewerState,
      }),
    ),
  );
  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 3,
          "local-viewer-doc": 12,
        },
        viewerState,
      }),
    ),
  );

  await waitFor(
    () => {
      assert.deepEqual(requests, [
        {
          activeDocumentId: "backend-doc",
          openDocumentIds: ["backend-doc"],
          pageByDocumentId: { "backend-doc": 3 },
        },
      ]);
    },
    { timeout: 1500 },
  );
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(API_URL, THREAD_ID),
    )?.workspaceState,
    {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 3 },
      schemaVersion: 1,
    },
  );
  assert.strictEqual(queryClient.getQueryData(listKey), cachedList);
  assert.strictEqual(queryClient.getQueryData(infiniteKey), cachedInfinite);
});

test("temporary same-scope hydration gating pauses offers without aborting the active request", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const requests: Array<{ body: unknown; signal: AbortSignal }> = [];
  let resolveFirstRequest!: (response: Response) => void;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push({
      body: JSON.parse(await request.clone().text()),
      signal: request.signal,
    });
    if (requests.length === 1) {
      return await new Promise<Response>((resolve) => {
        resolveFirstRequest = resolve;
      });
    }
    return Response.json({ ...payloadFromPage(2), schemaVersion: 1 });
  };
  const viewerState: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const renderHarness = (isWorkspaceHydrated: boolean, page: number) =>
    createElement(
      QueryHarness,
      { queryClient },
      createElement(PersistenceHarness, {
        currentPageByDocument: { "backend-doc": page },
        isWorkspaceHydrated,
        viewerState,
      }),
    );
  const view = render(renderHarness(true, 1));
  await waitFor(() => assert.equal(requests.length, 1), { timeout: 1500 });

  view.rerender(renderHarness(false, 2));
  assert.equal(requests[0].signal.aborted, false);
  resolveFirstRequest(
    Response.json({ ...payloadFromPage(1), schemaVersion: 1 }),
  );
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
  assert.equal(requests[0].signal.aborted, false);

  view.rerender(renderHarness(true, 2));
  await waitFor(() => assert.equal(requests.length, 2), { timeout: 1500 });
  assert.deepEqual(
    requests.map(({ body }) => body),
    [payloadFromPage(1), payloadFromPage(2)],
  );
});

test("thread workspace persistence reports recoverable rejections without retrying invalid payloads", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const recoverableErrors: unknown[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return createWorkspacePatchErrorResponse({
      code: "chat_workspace_state_invalid",
      status: 422,
    });
  };

  const viewerState = viewerStateWithLocalUpload();
  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        onThreadWorkspacePatchError: ({ error }) => {
          recoverableErrors.push(error);
          return { recoverable: true };
        },
        viewerState,
      }),
    ),
  );

  await waitFor(
    () => {
      assert.deepEqual(requests, [
        {
          activeDocumentId: "backend-doc",
          openDocumentIds: ["backend-doc"],
          pageByDocumentId: { "backend-doc": 1 },
        },
      ]);
      assert.equal(recoverableErrors.length, 1);
    },
    { timeout: 1500 },
  );

  view.rerender(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        onThreadWorkspacePatchError: ({ error }) => {
          recoverableErrors.push(error);
          return { recoverable: true };
        },
        viewerState,
      }),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
  assert.equal(recoverableErrors.length, 1);
});

test("thread workspace 404 recovery disables retry loops for the current scope", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const recoverableErrors: unknown[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return createWorkspacePatchErrorResponse({
      code: "thread_not_found",
      status: 404,
    });
  };

  const viewerState = viewerStateWithLocalUpload();
  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        onThreadWorkspacePatchError: ({ error }) => {
          recoverableErrors.push(error);
          return { disableThreadPatchForScope: true, recoverable: true };
        },
        viewerState,
      }),
    ),
  );

  await waitFor(
    () => {
      assert.equal(requests.length, 1);
      assert.equal(recoverableErrors.length, 1);
    },
    { timeout: 1500 },
  );

  view.rerender(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        currentPageByDocument: {
          "backend-doc": 2,
          "local-viewer-doc": 11,
        },
        onThreadWorkspacePatchError: ({ error }) => {
          recoverableErrors.push(error);
          return { disableThreadPatchForScope: true, recoverable: true };
        },
        viewerState,
      }),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
  assert.equal(recoverableErrors.length, 1);
});
