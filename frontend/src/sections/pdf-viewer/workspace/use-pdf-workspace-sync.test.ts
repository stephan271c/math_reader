import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useRef, useState } from "react";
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
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { usePdfWorkspaceSync } from "./use-pdf-workspace-sync";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const HYDRATION_SCOPE_KEY = `${API_URL}:${PROJECT_ID}:${THREAD_ID}`;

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
  const viewerStateRef = useRef(initialViewerState);
  const pageByViewerDocumentRef = useRef(currentPageByDocument);
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerStateRef.current,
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
    apiUrl: API_URL,
    closeDocument: async (documentId) => {
      onCloseDocument(documentId);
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
    currentPageByDocument: pageByViewerDocument,
    getViewerSnapshot: () => ({
      viewerState: viewerStateRef.current,
      currentPageByDocument: pageByViewerDocumentRef.current,
    }),
    hasDocumentIdsQuery: false,
    hydrationScopeKey: HYDRATION_SCOPE_KEY,
    isReady: true,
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
