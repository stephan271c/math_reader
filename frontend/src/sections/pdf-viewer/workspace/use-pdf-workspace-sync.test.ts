import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";

import type { DocumentRead } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/chat-api";
import {
  clearThreadWorkspaceStatePendingPersistence,
  isThreadWorkspaceStatePendingPersistence,
  markThreadWorkspaceStateAsPendingPersistence,
} from "@/lib/thread-workspace-state";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const HYDRATION_SCOPE_KEY = `${API_URL}:${PROJECT_ID}:${THREAD_ID}`;

function createWorkspacePatchErrorResponse() {
  return new Response(
    JSON.stringify({
      error: {
        code: "chat_workspace_state_invalid",
        details: { invalidDocumentIds: ["backend-doc"] },
        message: "Workspace patch rejected.",
        request_id: "req-workspace-rejected",
      },
    }),
    { headers: { "content-type": "application/json" }, status: 422 },
  );
}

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
  currentPageByDocument = {
    "backend-doc": 2,
    "local-viewer-doc": 10,
  },
  initialViewerState = viewerStateWithCapturedThreadWorkspace(),
  onCloseDocument,
  onOpenDocument,
  projectDocuments = [documentFixture("backend-doc")],
  threadWorkspace = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
    schemaVersion: 1,
  },
}: {
  currentPageByDocument?: Record<string, number>;
  initialViewerState?: ViewerState;
  onCloseDocument: (documentId: string) => void;
  onOpenDocument: (
    documentId: string,
    options?: { autoActivate?: boolean; initialPageNumber?: number },
  ) => void;
  projectDocuments?: DocumentRead[];
  threadWorkspace?: ChatThreadWorkspaceStateForApi;
}) {
  const [viewerState, setViewerState] = useState(initialViewerState);
  const [pageByViewerDocument, setPageByViewerDocument] = useState(
    currentPageByDocument,
  );
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerState,
  });

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    apiUrl: API_URL,
    closeDocument: async (documentId) => {
      onCloseDocument(documentId);
      setViewerState((current) => {
        const { [documentId]: _removed, ...documents } = current.documents;
        const openDocumentIds = current.openDocumentIds.filter(
          (openDocumentId) => openDocumentId !== documentId,
        );
        return {
          activeDocumentId:
            current.activeDocumentId === documentId
              ? (openDocumentIds[0] ?? null)
              : current.activeDocumentId,
          documents,
          openDocumentIds,
        };
      });
    },
    currentPageByDocument: pageByViewerDocument,
    hasDocumentIdsQuery: false,
    hydrationScopeKey: HYDRATION_SCOPE_KEY,
    isReady: true,
    openDocument: async (document, options) => {
      onOpenDocument(document.id, options);
      setViewerState((current) => ({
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
      }));
      const initialPageNumber = options?.initialPageNumber;
      if (initialPageNumber !== undefined) {
        setPageByViewerDocument((current) => ({
          ...current,
          [document.id]: initialPageNumber,
        }));
      }
    },
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync: true,
    projectId: PROJECT_ID,
    selectedDocumentIds: [],
    setSelectedDocumentIds: () => undefined,
    threadId: THREAD_ID,
    threadWorkspace,
    threadWorkspaceLoaded: true,
    viewerIdentity,
    viewerState,
  });
  return null;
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
          onCloseDocument: (documentId) => closedDocumentIds.push(documentId),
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

test("failed first-submit workspace patch can skip hydration without seeding autosave", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
  const pendingThreadWorkspace = markThreadWorkspaceStateAsPendingPersistence({
    apiUrl: API_URL,
    state: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    },
    threadId: THREAD_ID,
  });
  t.after(() => {
    clearThreadWorkspaceStatePendingPersistence({
      apiUrl: API_URL,
      state: pendingThreadWorkspace,
      threadId: THREAD_ID,
    });
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return createWorkspacePatchErrorResponse();
  };

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: createQueryClient() },
        createElement(SyncHarness, {
          onCloseDocument: (documentId) => closedDocumentIds.push(documentId),
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
          threadWorkspace: pendingThreadWorkspace,
        }),
      ),
    ),
  );

  await waitFor(
    () => {
      assert.deepEqual(requests[0], {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      });
      assert.deepEqual(closedDocumentIds, [
        "local-viewer-doc",
        "backend-doc",
      ]);
    },
    { timeout: 1500 },
  );
  assert.deepEqual(openedDocuments, []);
});

test("successful recovery autosave clears stale first-submit pending workspace", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
  const pendingThreadWorkspace = markThreadWorkspaceStateAsPendingPersistence({
    apiUrl: API_URL,
    state: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    },
    threadId: THREAD_ID,
  });
  t.after(() => {
    clearThreadWorkspaceStatePendingPersistence({
      apiUrl: API_URL,
      threadId: THREAD_ID,
    });
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const body = JSON.parse(await request.text());
    requests.push(body);
    if (requests.length === 1) {
      return createWorkspacePatchErrorResponse();
    }
    return Response.json({
      ...body,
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
          onCloseDocument: (documentId) => closedDocumentIds.push(documentId),
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
          threadWorkspace: pendingThreadWorkspace,
        }),
      ),
    ),
  );

  await waitFor(
    () => {
      assert.deepEqual(requests, [
        {
          activeDocumentId: "backend-doc",
          openDocumentIds: ["backend-doc"],
          pageByDocumentId: { "backend-doc": 2 },
        },
        {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      ]);
      assert.deepEqual(closedDocumentIds, [
        "local-viewer-doc",
        "backend-doc",
      ]);
      assert.equal(
        isThreadWorkspaceStatePendingPersistence({
          apiUrl: API_URL,
          state: pendingThreadWorkspace,
          threadId: THREAD_ID,
        }),
        false,
      );
    },
    { timeout: 2500 },
  );
  assert.deepEqual(openedDocuments, []);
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
          onCloseDocument: (documentId) => closedDocumentIds.push(documentId),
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
