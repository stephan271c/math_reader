import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import { useWorkspacePersistence } from "./use-workspace-persistence";

function QueryHarness({ children }: { children: ReactNode }) {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });

  return createElement(QueryClientProvider, { client: queryClient }, children);
}

function PersistenceHarness({
  closeDocument = async () => undefined,
  currentPageByDocument,
  projectDocuments = [documentFixture("backend-doc")],
  seededThreadWorkspacePayload = null,
  viewerState,
}: {
  closeDocument?: (documentId: string) => Promise<void>;
  currentPageByDocument: Record<string, number>;
  projectDocuments?: ReturnType<typeof documentFixture>[];
  seededThreadWorkspacePayload?: Parameters<
    typeof useWorkspacePersistence
  >[0]["seededThreadWorkspacePayload"];
  viewerState: ViewerState;
}) {
  useWorkspacePersistence({
    apiUrl: "http://api.test",
    closeDocument,
    currentPageByDocument,
    hydrationScopeKey: "http://api.test:project-1:thread-1",
    isWorkspaceHydrated: true,
    projectDocuments,
    projectId: "project-1",
    seededThreadWorkspacePayload,
    threadId: "thread-1",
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

test("thread workspace persistence skips an already seeded first-submit payload", async (t) => {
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
      pageByDocumentId: { "backend-doc": 3 },
      schemaVersion: 1,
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
        viewerState,
      }),
    ),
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
        viewerState,
      }),
    ),
  );
  view.rerender(
    createElement(
      QueryHarness,
      null,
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
});

test("thread workspace recovery closes rejected and local-only docs without retrying invalid payloads", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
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
        closeDocument: async (documentId) => {
          closedDocumentIds.push(documentId);
        },
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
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
      assert.deepEqual(closedDocumentIds.sort(), [
        "backend-doc",
        "local-viewer-doc",
      ]);
    },
    { timeout: 1500 },
  );

  view.rerender(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        closeDocument: async (documentId) => {
          closedDocumentIds.push(documentId);
        },
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        viewerState,
      }),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
});

test("thread workspace 404 recovery disables retry loops without closing resolved project docs", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const closedDocumentIds: string[] = [];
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
        closeDocument: async (documentId) => {
          closedDocumentIds.push(documentId);
        },
        currentPageByDocument: {
          "backend-doc": 1,
          "local-viewer-doc": 10,
        },
        viewerState,
      }),
    ),
  );

  await waitFor(
    () => {
      assert.equal(requests.length, 1);
      assert.deepEqual(closedDocumentIds, ["local-viewer-doc"]);
    },
    { timeout: 1500 },
  );

  view.rerender(
    createElement(
      QueryHarness,
      null,
      createElement(PersistenceHarness, {
        closeDocument: async (documentId) => {
          closedDocumentIds.push(documentId);
        },
        currentPageByDocument: {
          "backend-doc": 2,
          "local-viewer-doc": 11,
        },
        viewerState,
      }),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
});
