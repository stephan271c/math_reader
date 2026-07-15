import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "./pdf-workspace-hydration-failure-surface";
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

function requireHydrationFailureView(
  failure: PdfWorkspaceHydrationFailureView | null,
): PdfWorkspaceHydrationFailureView {
  assert.ok(failure);
  return failure;
}

function SyncHarness({
  apiUrl = API_URL,
  currentPageByDocument = DEFAULT_CURRENT_PAGE_BY_DOCUMENT,
  initialViewerState = viewerStateWithCapturedThreadWorkspace(),
  hydrationScopeKey = HYDRATION_SCOPE_KEY,
  hasDocumentIdsQuery = false,
  onCloseDocument,
  onHydrationFailureView,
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
  onCloseDocument: (documentId: string) => Promise<void> | void;
  onHydrationFailureView?: (
    failure: PdfWorkspaceHydrationFailureView | null,
  ) => void;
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

  const { hydrationFailure } = usePdfWorkspaceSync({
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
  useEffect(() => {
    onHydrationFailureView?.(hydrationFailure);
  }, [hydrationFailure, onHydrationFailureView]);

  return hydrationFailure
    ? createElement(PdfWorkspaceHydrationFailureSurface, {
        failure: hydrationFailure,
      })
    : null;
}

function workspaceState(page: number): ChatThreadWorkspaceStateForApi {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": page },
    schemaVersion: 1,
  };
}

test("matching thread detail workspace hydrates without a thread mutation request", async (t) => {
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

  await new Promise<void>((resolve) => setImmediate(resolve));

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
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(requests, []);
});

test("viewer changes after thread hydration are not reconciled back to the thread snapshot", async () => {
  const queryClient = createQueryClient();
  const projectDocuments = [
    documentFixture("backend-doc"),
    documentFixture("new-doc"),
  ];
  const closedDocumentIds: string[] = [];
  const openedDocumentIds: string[] = [];
  const initialViewerState: ViewerState = {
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
  const changedViewerState: ViewerState = {
    activeDocumentId: "new-doc",
    openDocumentIds: ["backend-doc", "new-doc"],
    documents: {
      ...initialViewerState.documents,
      "new-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "new-doc",
        name: "New.pdf",
        status: "loaded",
      }),
    },
  };
  const renderHarness = (viewerStateOverride: ViewerState) =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          initialViewerState,
          onCloseDocument: (documentId) => {
            closedDocumentIds.push(documentId);
          },
          onOpenDocument: (documentId) => {
            openedDocumentIds.push(documentId);
          },
          projectDocuments,
          viewerStateOverride,
        }),
      ),
    );

  const view = render(renderHarness(initialViewerState));
  await new Promise<void>((resolve) => setImmediate(resolve));

  view.rerender(renderHarness(changedViewerState));
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(closedDocumentIds, []);
  assert.deepEqual(openedDocumentIds, []);
});

test(
  "hydration recovery remains one inline surface until its target changes",
  { timeout: 10_000 },
  async (t) => {
    const failureMessage = "persistent hydration failure";
    const queryClient = createQueryClient();
    let openAttempts = 0;
    t.mock.method(console, "error", () => undefined);

    const renderHarness = (projectDocumentsReadyForWorkspaceSync: boolean) =>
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
              throw new Error(failureMessage);
            },
            projectDocumentsReadyForWorkspaceSync,
          }),
        ),
      );

    const view = render(renderHarness(true));
    await waitFor(() => {
      assert.equal(openAttempts, 1);
      assert.equal(view.getAllByRole("alert").length, 1);
      assert.equal(
        view.getByRole("heading", {
          name: "Failed to load PDF workspace",
        }).tagName,
        "H2",
      );
      assert.ok(view.getByText(failureMessage));
      assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
    });
    const initialSurface = view.getByRole("alert").parentElement;
    assert.ok(initialSurface);

    await new Promise<void>((resolve) => setTimeout(resolve, 4_050));
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.ok(view.getByText(failureMessage));

    view.rerender(renderHarness(true));
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(openAttempts, 1);
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

    view.rerender(renderHarness(false));
    await waitFor(() => {
      assert.equal(view.queryByRole("alert"), null);
    });
  },
);

test("inline hydration recovery normalizes blank and non-Error failures", () => {
  const failure = {
    error: new Error("   "),
    retry: () => false,
    targetKey: "target-a",
  };
  const view = render(
    createElement(PdfWorkspaceHydrationFailureSurface, { failure }),
  );

  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
  view.rerender(
    createElement(PdfWorkspaceHydrationFailureSurface, {
      failure: { ...failure, error: "not-an-error" },
    }),
  );
  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
});

test("inline hydration Retry admits the current target once while persistence stays gated", async (t) => {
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
  await waitFor(() => {
    assert.equal(closeAttempts, 1);
    assert.ok(view.getByText("transient close failure"));
    assert.equal(view.getAllByRole("alert").length, 1);
  });
  const initialSurface = view.getByRole("alert").parentElement;
  assert.ok(initialSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(view.getByRole("alert").parentElement, initialSurface);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

  failClose = false;
  const retry = view.getByRole("button", { name: "Retry" });
  retry.click();
  retry.click();
  await waitFor(() => assert.equal(closeAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.deepEqual(requests, []);
  assert.deepEqual(openedDocumentIds, []);

  releaseRetryClose();
  await waitFor(() => {
    assert.deepEqual(openedDocumentIds, ["backend-doc"]);
    assert.equal(view.queryByRole("alert"), null);
  });
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.deepEqual(requests, []);
});

test("an immediate retry failure updates one inline target surface", async (t) => {
  const queryClient = createQueryClient();
  const initialFailure = "initial hydration failure";
  const replacementFailure = "replacement hydration failure";
  let openAttempts = 0;
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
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
          onHydrationFailureView: captureFailure,
          onOpenDocument: async () => {
            openAttempts += 1;
            throw new Error(
              openAttempts === 1 ? initialFailure : replacementFailure,
            );
          },
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText(initialFailure));
    assert.ok(currentFailure);
  });
  const initialTargetKey =
    requireHydrationFailureView(currentFailure).targetKey;

  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => {
    assert.equal(openAttempts, 2);
    assert.ok(view.getByText(replacementFailure));
    assert.ok(currentFailure);
    assert.equal(currentFailure.targetKey, initialTargetKey);
  });
  assert.equal(view.queryByText(initialFailure), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  const replacementSurface = view.getByRole("alert").parentElement;
  assert.ok(replacementSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts, 2);
  assert.equal(view.getByRole("alert").parentElement, replacementSurface);
});

test("inline hydration recovery follows the current target and captured retry is inert after unmount", async (t) => {
  const queryClient = createQueryClient();
  const openAttempts: string[] = [];
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
  t.mock.method(console, "error", () => undefined);

  const renderHarness = (selectedDocumentIds: string[]) =>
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
          onHydrationFailureView: captureFailure,
          onOpenDocument: async (documentId) => {
            openAttempts.push(documentId);
            throw new Error(`${documentId} failed`);
          },
          projectDocuments: [
            documentFixture("doc-a"),
            documentFixture("doc-b"),
          ],
          selectedDocumentIds,
          threadId: null,
          threadWorkspace: null,
        }),
      ),
    );

  const view = render(renderHarness(["doc-a"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a"]);
    assert.ok(view.getByText("doc-a failed"));
    assert.ok(currentFailure);
  });
  const targetAKey = requireHydrationFailureView(currentFailure).targetKey;
  const capturedTargetARetry =
    requireHydrationFailureView(currentFailure).retry;

  view.rerender(renderHarness(["doc-b"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);
    assert.ok(view.getByText("doc-b failed"));
    assert.ok(currentFailure);
    assert.notEqual(currentFailure.targetKey, targetAKey);
  });
  assert.equal(view.queryByText("doc-a failed"), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  assert.equal(capturedTargetARetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);

  const capturedRetry = requireHydrationFailureView(currentFailure).retry;
  const attemptCount = openAttempts.length;
  view.unmount();

  assert.equal(capturedRetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts.length, attemptCount);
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

  const view = render(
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

  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText("transient route open failure"));
  });
  assert.deepEqual(selectedDocumentUpdates, []);

  failOpen = false;
  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => assert.equal(openAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(selectedDocumentUpdates, []);

  releaseRetryOpen();
  await waitFor(() => {
    assert.equal(view.queryByRole("alert"), null);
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
