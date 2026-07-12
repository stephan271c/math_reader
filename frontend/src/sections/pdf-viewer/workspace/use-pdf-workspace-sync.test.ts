import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { toast } from "sonner";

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
  isReady = true,
  onCloseDocument,
  onOpenDocument,
  projectDocuments = [documentFixture("backend-doc")],
  projectDocumentsReadyForWorkspaceSync = true,
  projectId = PROJECT_ID,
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
  hydrationScopeKey?: string;
  initialViewerState?: ViewerState;
  isReady?: boolean;
  onCloseDocument: (documentId: string) => Promise<void> | void;
  onOpenDocument: (
    documentId: string,
    options?: { autoActivate?: boolean; initialPageNumber?: number },
  ) => void;
  projectDocuments?: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  projectId?: string;
  threadId?: string;
  threadWorkspace?: ChatThreadWorkspaceStateForApi;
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
    hasDocumentIdsQuery: false,
    hydrationScopeKey,
    isReady,
    openDocument: async (document, options) => {
      onOpenDocument(document.id, options);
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
    selectedDocumentIds: [],
    setSelectedDocumentIds: () => undefined,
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
