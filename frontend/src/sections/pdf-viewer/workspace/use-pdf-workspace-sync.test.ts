import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useLayoutEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import {
  ThreadWorkspaceHandoffProvider,
  useThreadWorkspaceHandoff,
} from "./thread-workspace-handoff";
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

function SeededHandoffGate({ children }: { children: ReactNode }) {
  const { recordThreadWorkspaceHandoff, threadWorkspaceHandoff } =
    useThreadWorkspaceHandoff();

  useLayoutEffect(() => {
    recordThreadWorkspaceHandoff({
      apiUrl: API_URL,
      projectId: PROJECT_ID,
      seedPersistenceSignature: true,
      threadId: THREAD_ID,
      workspaceState: {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      },
    });
  }, [recordThreadWorkspaceHandoff]);

  return threadWorkspaceHandoff ? children : null;
}

function SyncHarness({
  onCloseDocument,
  onOpenDocument,
}: {
  onCloseDocument: (documentId: string) => void;
  onOpenDocument: (documentId: string) => void;
}) {
  const viewerState = viewerStateWithCapturedThreadWorkspace();
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerState,
  });

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    apiUrl: API_URL,
    closeDocument: async (documentId) => {
      onCloseDocument(documentId);
    },
    currentPageByDocument: {
      "backend-doc": 2,
      "local-viewer-doc": 10,
    },
    hasDocumentIdsQuery: false,
    hydrationScopeKey: HYDRATION_SCOPE_KEY,
    isReady: true,
    openDocument: async (document) => {
      onOpenDocument(document.id);
    },
    projectDocuments: [documentFixture("backend-doc")],
    projectDocumentsReadyForWorkspaceSync: true,
    projectId: PROJECT_ID,
    selectedDocumentIds: [],
    setSelectedDocumentIds: () => undefined,
    threadId: THREAD_ID,
    threadWorkspace: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    },
    threadWorkspaceLoaded: true,
    viewerIdentity,
    viewerState,
  });
  return null;
}

test("first-submit handoff marks the new thread scope hydrated and seeds persistence", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocumentIds: string[] = [];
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
        createElement(
          ThreadWorkspaceHandoffProvider,
          null,
          createElement(
            SeededHandoffGate,
            null,
            createElement(SyncHarness, {
              onCloseDocument: (documentId) =>
                closedDocumentIds.push(documentId),
              onOpenDocument: (documentId) =>
                openedDocumentIds.push(documentId),
            }),
          ),
        ),
      ),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));

  assert.deepEqual(closedDocumentIds, []);
  assert.deepEqual(openedDocumentIds, []);
  assert.deepEqual(requests, []);
});
