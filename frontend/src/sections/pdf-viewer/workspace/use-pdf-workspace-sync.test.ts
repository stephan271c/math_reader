import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { toast, type ToastT } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import { queryKeys } from "@/lib/query-keys";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { VisibleWorkspaceScope } from "@/sections/workspace/workspace-navigation";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const HYDRATION_SCOPE_KEY = `${API_URL}:${PROJECT_ID}:${THREAD_ID}`;
const DEFAULT_CURRENT_PAGE_BY_DOCUMENT = {
  "backend-doc": 2,
  "local-viewer-doc": 10,
};

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function viewerStateWithCapturedThreadWorkspace(): ViewerState {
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

function SyncHarness({
  apiUrl = API_URL,
  currentPageByDocument = DEFAULT_CURRENT_PAGE_BY_DOCUMENT,
  initialViewerState = viewerStateWithCapturedThreadWorkspace(),
  hydrationScopeKey = HYDRATION_SCOPE_KEY,
  hasDocumentIdsQuery = false,
  isReady = true,
  onCloseDocument,
  onOpenDocument,
  projectDocuments = [documentFixture("backend-doc")],
  projectDocumentsReadyForWorkspaceSync = true,
  projectId = PROJECT_ID,
  selectedDocumentIds = [],
  setSelectedDocumentIds = () => undefined,
  threadId = THREAD_ID,
  threadWorkspace = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
    schemaVersion: 1,
  },
  threadWorkspaceLoaded = true,
  viewerStateOverride,
}: {
  apiUrl?: string;
  currentPageByDocument?: Record<string, number>;
  hasDocumentIdsQuery?: boolean;
  hydrationScopeKey?: string;
  initialViewerState?: ViewerState;
  isReady?: boolean;
  onCloseDocument: (documentId: string) => Promise<void> | void;
  onOpenDocument: (
    documentId: string,
    options?: { autoActivate?: boolean; initialPageNumber?: number },
  ) => unknown;
  projectDocuments?: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  projectId?: string;
  selectedDocumentIds?: string[];
  setSelectedDocumentIds?: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => void | Promise<void>;
  threadId?: string | null;
  threadWorkspace?: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded?: boolean;
  viewerStateOverride?: ViewerState;
}) {
  const [viewerState, setViewerState] = useState(initialViewerState);
  const [pageByViewerDocument, setPageByViewerDocument] = useState(
    currentPageByDocument,
  );
  const viewerStateRef = useRef(initialViewerState);
  const pageByViewerDocumentRef = useRef(currentPageByDocument);
  const viewerStateForSync = viewerStateOverride ?? viewerState;
  const currentPageByDocumentForSync = viewerStateOverride
    ? currentPageByDocument
    : pageByViewerDocument;
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerStateOverride ?? viewerStateRef.current,
  });

  usePdfWorkspaceSync({
    activateDocument: (documentId) => {
      const nextState = {
        ...viewerStateRef.current,
        activeDocumentId: documentId,
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
    },
    apiUrl,
    closeDocument: async (documentId) => {
      await onCloseDocument(documentId);
      const current = viewerStateRef.current;
      const { [documentId]: _removed, ...documents } = current.documents;
      const openDocumentIds = current.openDocumentIds.filter(
        (openDocumentId) => openDocumentId !== documentId,
      );
      const nextState = {
        activeDocumentId:
          current.activeDocumentId === documentId
            ? (openDocumentIds[0] ?? null)
            : current.activeDocumentId,
        documents,
        openDocumentIds,
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
    },
    currentPageByDocument: currentPageByDocumentForSync,
    getViewerSnapshot: () => ({
      viewerState: viewerStateOverride ?? viewerStateRef.current,
      currentPageByDocument: viewerStateOverride
        ? currentPageByDocument
        : pageByViewerDocumentRef.current,
    }),
    hasDocumentIdsQuery,
    hydrationScopeKey,
    isReady,
    openDocument: async (document, options) => {
      await onOpenDocument(document.id, options);
      const current = viewerStateRef.current;
      const nextState = {
        activeDocumentId:
          options?.autoActivate === false
            ? current.activeDocumentId
            : document.id,
        documents: {
          ...current.documents,
          [document.id]: createProjectViewerDocumentSnapshot({
            error: null,
            id: document.id,
            name: document.title,
            status: "loaded",
          }),
        },
        openDocumentIds: current.openDocumentIds.includes(document.id)
          ? current.openDocumentIds
          : [...current.openDocumentIds, document.id],
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
      const initialPageNumber = options?.initialPageNumber;
      if (initialPageNumber !== undefined) {
        const nextPages = {
          ...pageByViewerDocumentRef.current,
          [document.id]: initialPageNumber,
        };
        pageByViewerDocumentRef.current = nextPages;
        setPageByViewerDocument(nextPages);
      }
    },
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    projectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadId,
    threadWorkspace,
    threadWorkspaceLoaded,
    viewerIdentity,
    viewerState: viewerStateForSync,
  });
  return null;
}

function workspaceState(page: number): ChatThreadWorkspaceStateForApi {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": page },
    schemaVersion: 1,
  };
}

function chatThreadFixture({
  projectId,
  threadId,
  workspace,
}: {
  projectId: string;
  threadId: string;
  workspace: ChatThreadWorkspaceStateForApi;
}): ChatThread {
  return {
    created_at: "2026-01-01T00:00:00.000Z",
    id: threadId,
    preview: threadId,
    project_id: projectId,
    title: threadId,
    updated_at: "2026-01-01T00:00:00.000Z",
    workspaceState: workspace,
  };
}

test("matching thread detail workspace marks the new thread scope hydrated and seeds persistence", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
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

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: createQueryClient() },
        createElement(SyncHarness, {
          onCloseDocument: (documentId) => {
            closedDocumentIds.push(documentId);
          },
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
        }),
      ),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));

  assert.deepEqual(closedDocumentIds, []);
  assert.deepEqual(openedDocuments, []);
  assert.deepEqual(requests, []);
});

test("thread detail workspace hydrates stale viewer state without close/open churn afterward", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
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

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: createQueryClient() },
        createElement(SyncHarness, {
          currentPageByDocument: {
            "stale-doc": 5,
          },
          initialViewerState: {
            activeDocumentId: "stale-doc",
            openDocumentIds: ["stale-doc"],
            documents: {
              "stale-doc": createProjectViewerDocumentSnapshot({
                error: null,
                id: "stale-doc",
                name: "Stale.pdf",
                status: "loaded",
              }),
            },
          },
          onCloseDocument: (documentId) => {
            closedDocumentIds.push(documentId);
          },
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
          projectDocuments: [
            documentFixture("stale-doc"),
            documentFixture("backend-doc"),
          ],
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.deepEqual(closedDocumentIds, ["stale-doc"]);
    assert.deepEqual(openedDocuments, [
      { documentId: "backend-doc", initialPageNumber: 2 },
    ]);
  });
  await new Promise((resolve) => setTimeout(resolve, 600));

  assert.deepEqual(requests, []);
});

test("hydration failure toast retries the current target once while persistence stays gated", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: unknown[] = [];
  const openedDocumentIds: string[] = [];
  let closeAttempts = 0;
  let failClose = true;
  let releaseRetryClose!: () => void;
  const retryCloseReleased = new Promise<void>((resolve) => {
    releaseRetryClose = resolve;
  });
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(await request.clone().json());
    return Response.json(workspaceState(2));
  };
  const hydrationToastCount = toast
    .getToasts()
    .filter(
      (entry) =>
        "title" in entry && entry.title === "Failed to load PDF workspace",
    ).length;

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: { "stale-doc": 1 },
          initialViewerState: {
            activeDocumentId: "stale-doc",
            documents: {
              "stale-doc": createProjectViewerDocumentSnapshot({
                error: null,
                id: "stale-doc",
                name: "Stale.pdf",
                status: "loaded",
              }),
            },
            openDocumentIds: ["stale-doc"],
          },
          onCloseDocument: async () => {
            closeAttempts += 1;
            if (failClose) throw new Error("transient close failure");
            await retryCloseReleased;
          },
          onOpenDocument: (documentId) => {
            openedDocumentIds.push(documentId);
          },
          projectDocuments: [
            documentFixture("stale-doc"),
            documentFixture("backend-doc"),
          ],
        }),
      ),
    );

  const view = render(renderHarness());
  const hydrationFailureToast = () =>
    toast
      .getToasts()
      .filter((entry): entry is ToastT => "title" in entry)
      .findLast((entry) => entry.title === "Failed to load PDF workspace");
  await waitFor(() => {
    assert.ok(hydrationFailureToast());
    assert.equal(closeAttempts, 1);
  });

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(
    toast
      .getToasts()
      .filter(
        (entry) =>
          "title" in entry && entry.title === "Failed to load PDF workspace",
      ).length,
    hydrationToastCount + 1,
  );

  const failureToast = hydrationFailureToast();
  assert.ok(failureToast);
  const action = failureToast.action;
  assert.ok(action && typeof action === "object" && "onClick" in action);
  failClose = false;
  action.onClick(undefined as never);
  await waitFor(() => assert.equal(closeAttempts, 2));
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.deepEqual(requests, []);
  assert.deepEqual(openedDocumentIds, []);

  releaseRetryClose();
  await waitFor(() => {
    assert.deepEqual(openedDocumentIds, ["backend-doc"]);
  });
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.deepEqual(requests, []);
});

test("failed retry with the same error publishes one new toast without retrying again", async (t) => {
  const queryClient = createQueryClient();
  const repeatedFailure = new Error("repeated open failure");
  const retryActions: Array<(event: never) => void> = [];
  let openAttempts = 0;
  const toastError = t.mock.method(
    toast,
    "error",
    (
      _message: Parameters<typeof toast.error>[0],
      options: Parameters<typeof toast.error>[1],
    ) => {
      const action = options?.action;
      if (action && typeof action === "object" && "onClick" in action) {
        retryActions.push(action.onClick);
      }
      return "toast-id";
    },
  );
  t.mock.method(console, "error", () => undefined);

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onCloseDocument: () => undefined,
          onOpenDocument: async () => {
            openAttempts += 1;
            throw repeatedFailure;
          },
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.equal(toastError.mock.callCount(), 1);
    assert.equal(retryActions.length, 1);
  });

  retryActions[0]?.(undefined as never);
  await waitFor(() => {
    assert.equal(openAttempts, 2);
    assert.equal(toastError.mock.callCount(), 2);
    assert.equal(retryActions.length, 2);
  });

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts, 2);
  assert.equal(toastError.mock.callCount(), 2);
});

test("selected document route sync stays gated until retry reaches hydrated", async (t) => {
  const queryClient = createQueryClient();
  const selectedDocumentUpdates: Array<{
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }> = [];
  let openAttempts = 0;
  let failOpen = true;
  let releaseRetryOpen!: () => void;
  const retryOpenReleased = new Promise<void>((resolve) => {
    releaseRetryOpen = resolve;
  });
  t.mock.method(console, "error", () => undefined);

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          hasDocumentIdsQuery: true,
          hydrationScopeKey: `${API_URL}:${PROJECT_ID}:`,
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onCloseDocument: () => undefined,
          onOpenDocument: async () => {
            openAttempts += 1;
            if (failOpen) throw new Error("transient route open failure");
            await retryOpenReleased;
          },
          projectDocuments: [documentFixture("backend-doc")],
          selectedDocumentIds: ["backend-doc", "missing-doc"],
          setSelectedDocumentIds: (input) => {
            selectedDocumentUpdates.push(input);
          },
          threadId: null,
          threadWorkspace: null,
        }),
      ),
    ),
  );

  const routeFailureToast = () =>
    toast
      .getToasts()
      .filter((entry): entry is ToastT => "description" in entry)
      .findLast(
        (entry) => entry.description === "transient route open failure",
      );
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(routeFailureToast());
  });
  assert.deepEqual(selectedDocumentUpdates, []);

  const action = routeFailureToast()?.action;
  assert.ok(action && typeof action === "object" && "onClick" in action);
  failOpen = false;
  action.onClick(undefined as never);
  await waitFor(() => assert.equal(openAttempts, 2));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(selectedDocumentUpdates, []);

  releaseRetryOpen();
  await waitFor(() => {
    assert.ok(selectedDocumentUpdates.length > 0);
    assert.deepEqual(selectedDocumentUpdates.at(-1), {
      documentIds: ["backend-doc"],
      visibleScope: {
        apiUrl: API_URL,
        projectId: PROJECT_ID,
        threadId: null,
      },
    });
  });
});

test("stale 404 reconciliation cannot affect a replacement workspace scope", async (t) => {
  const oldApiUrl = "http://old-api.test";
  const oldProjectId = "old-project";
  const oldThreadId = "old-thread";
  const oldHydrationScopeKey = `${oldApiUrl}:${oldProjectId}:${oldThreadId}`;
  const newApiUrl = "http://new-api.test";
  const newProjectId = "new-project";
  const newThreadId = "new-thread";
  const newHydrationScopeKey = `${newApiUrl}:${newProjectId}:${newThreadId}`;
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: Array<{
    body: unknown;
    signal: AbortSignal;
    url: string;
  }> = [];
  const closedDocumentIds: string[] = [];
  let resolveOldPatch!: (response: Response) => void;
  let releaseOldClose!: () => void;
  const oldCloseReleased = new Promise<void>((resolve) => {
    releaseOldClose = resolve;
  });
  const toastMessage = t.mock.method(toast, "message", () => "toast-id");
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push({
      body: await request.clone().json(),
      signal: request.signal,
      url: request.url,
    });
    if (requests.length === 1) {
      return await new Promise<Response>((resolve) => {
        resolveOldPatch = resolve;
      });
    }
    return Response.json(workspaceState(3));
  };

  const oldCachedWorkspace = workspaceState(1);
  const newCachedWorkspace = workspaceState(2);
  queryClient.setQueryData(
    queryKeys.chatThread(oldApiUrl, oldThreadId),
    chatThreadFixture({
      projectId: oldProjectId,
      threadId: oldThreadId,
      workspace: oldCachedWorkspace,
    }),
  );
  queryClient.setQueryData(
    queryKeys.chatThread(newApiUrl, newThreadId),
    chatThreadFixture({
      projectId: newProjectId,
      threadId: newThreadId,
      workspace: newCachedWorkspace,
    }),
  );

  const backendOnlyViewerState: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
      }),
    },
  };
  const viewerStateWithLocalDocument: ViewerState = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc", "local-viewer-doc"],
    documents: {
      ...backendOnlyViewerState.documents,
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        error: null,
        name: "Local.pdf",
        status: "loaded",
        viewerId: "local-viewer-doc",
      }),
    },
  };
  const renderHarness = ({
    apiUrl,
    hydrationScopeKey,
    page,
    projectId,
    threadId,
    threadWorkspaceLoaded,
    viewerStateOverride,
  }: {
    apiUrl: string;
    hydrationScopeKey: string;
    page: number;
    projectId: string;
    threadId: string;
    threadWorkspaceLoaded: boolean;
    viewerStateOverride: ViewerState;
  }) =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          apiUrl,
          currentPageByDocument: { "backend-doc": page },
          hydrationScopeKey,
          initialViewerState: backendOnlyViewerState,
          onCloseDocument: async (documentId) => {
            closedDocumentIds.push(documentId);
            await oldCloseReleased;
          },
          onOpenDocument: () => undefined,
          projectId,
          threadId,
          threadWorkspace: workspaceState(page),
          threadWorkspaceLoaded,
          viewerStateOverride,
        }),
      ),
    );

  const view = render(
    renderHarness({
      apiUrl: oldApiUrl,
      hydrationScopeKey: oldHydrationScopeKey,
      page: 1,
      projectId: oldProjectId,
      threadId: oldThreadId,
      threadWorkspaceLoaded: true,
      viewerStateOverride: backendOnlyViewerState,
    }),
  );
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 0);

  view.rerender(
    renderHarness({
      apiUrl: oldApiUrl,
      hydrationScopeKey: oldHydrationScopeKey,
      page: 3,
      projectId: oldProjectId,
      threadId: oldThreadId,
      threadWorkspaceLoaded: true,
      viewerStateOverride: backendOnlyViewerState,
    }),
  );
  await waitFor(() => assert.equal(requests.length, 1), { timeout: 1500 });

  view.rerender(
    renderHarness({
      apiUrl: oldApiUrl,
      hydrationScopeKey: oldHydrationScopeKey,
      page: 3,
      projectId: oldProjectId,
      threadId: oldThreadId,
      threadWorkspaceLoaded: true,
      viewerStateOverride: viewerStateWithLocalDocument,
    }),
  );
  await waitFor(() => {
    assert.deepEqual(
      requests.map(({ body }) => body),
      [
        {
          activeDocumentId: "backend-doc",
          openDocumentIds: ["backend-doc"],
          pageByDocumentId: { "backend-doc": 3 },
        },
      ],
    );
  });
  resolveOldPatch(
    new Response(
      JSON.stringify({
        error: {
          code: "chat_thread_not_found",
          details: {},
          message: "Thread not found.",
          request_id: "req-old-404",
        },
      }),
      { headers: { "content-type": "application/json" }, status: 404 },
    ),
  );
  await waitFor(() =>
    assert.deepEqual(closedDocumentIds, ["local-viewer-doc"]),
  );

  view.rerender(
    renderHarness({
      apiUrl: newApiUrl,
      hydrationScopeKey: newHydrationScopeKey,
      page: 2,
      projectId: newProjectId,
      threadId: newThreadId,
      threadWorkspaceLoaded: false,
      viewerStateOverride: viewerStateWithLocalDocument,
    }),
  );
  await waitFor(() => assert.equal(requests[0].signal.aborted, true));
  releaseOldClose();
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(toastMessage.mock.callCount(), 0);
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(oldApiUrl, oldThreadId),
    )?.workspaceState,
    oldCachedWorkspace,
  );
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(newApiUrl, newThreadId),
    )?.workspaceState,
    newCachedWorkspace,
  );

  view.rerender(
    renderHarness({
      apiUrl: newApiUrl,
      hydrationScopeKey: newHydrationScopeKey,
      page: 2,
      projectId: newProjectId,
      threadId: newThreadId,
      threadWorkspaceLoaded: true,
      viewerStateOverride: viewerStateWithLocalDocument,
    }),
  );
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);

  view.rerender(
    renderHarness({
      apiUrl: newApiUrl,
      hydrationScopeKey: newHydrationScopeKey,
      page: 3,
      projectId: newProjectId,
      threadId: newThreadId,
      threadWorkspaceLoaded: true,
      viewerStateOverride: viewerStateWithLocalDocument,
    }),
  );
  await waitFor(() => assert.equal(requests.length, 2), { timeout: 1500 });

  assert.equal(requests[1].url.startsWith(newApiUrl), true);
  assert.deepEqual(requests[1].body, {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 3 },
  });
  await waitFor(() =>
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(newApiUrl, newThreadId),
      )?.workspaceState,
      workspaceState(3),
    ),
  );
  assert.equal(toastMessage.mock.callCount(), 0);
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(oldApiUrl, oldThreadId),
    )?.workspaceState,
    oldCachedWorkspace,
  );
});
