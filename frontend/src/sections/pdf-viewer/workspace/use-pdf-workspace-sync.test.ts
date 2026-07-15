import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { toast } from "sonner";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { VisibleWorkspaceScope } from "@/sections/workspace/workspace-navigation";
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
  isReady = true,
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
  isReady?: boolean;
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

  const hydrationFailure = usePdfWorkspaceSync({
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

function rejectedDocumentRecoveryViewerState(): ViewerState {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc", "other-backend-doc", "local-viewer-doc"],
    documents: {
      "backend-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
      }),
      "other-backend-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "other-backend-doc",
        name: "Other.pdf",
        status: "loaded",
      }),
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        error: null,
        name: "Local.pdf",
        status: "loaded",
        viewerId: "local-viewer-doc",
      }),
    },
  };
}

function rejectedDocumentRecoveryWorkspaceState(
  page: number,
): ChatThreadWorkspaceStateForApi {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc", "other-backend-doc"],
    pageByDocumentId: {
      "backend-doc": page,
      "other-backend-doc": 6,
    },
    schemaVersion: 1,
  };
}

function workspacePatchErrorResponse({
  code,
  details = {},
  status,
}: {
  code: string;
  details?: Record<string, unknown>;
  status: number;
}): Response {
  return Response.json(
    {
      error: {
        code,
        details,
        message: "Workspace patch rejected.",
        request_id: `req-${status}`,
      },
    },
    { status },
  );
}

function recoveryHarnessElement({
  onCloseDocument,
  onOpenDocument = () => undefined,
  page,
  queryClient,
  viewerState,
}: {
  onCloseDocument: (documentId: string) => Promise<void> | void;
  onOpenDocument?: (documentId: string) => unknown;
  page: number;
  queryClient: QueryClient;
  viewerState: ViewerState;
}) {
  return createElement(
    SearchParamsContext.Provider,
    { value: new URLSearchParams() },
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(SyncHarness, {
        currentPageByDocument: {
          "backend-doc": page,
          "local-viewer-doc": 10,
          "other-backend-doc": 6,
        },
        initialViewerState: viewerState,
        onCloseDocument,
        onOpenDocument,
        projectDocuments: [
          documentFixture("backend-doc"),
          documentFixture("other-backend-doc"),
        ],
        threadWorkspace: rejectedDocumentRecoveryWorkspaceState(page),
        viewerStateOverride: viewerState,
      }),
    ),
  );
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

test(
  "hydration recovery remains one inline surface until its target changes",
  { timeout: 10_000 },
  async (t) => {
    const failureMessage = "persistent hydration failure";
    const queryClient = createQueryClient();
    let openAttempts = 0;
    t.mock.method(console, "error", () => undefined);

    const renderHarness = (isReady: boolean) =>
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
            isReady,
            onCloseDocument: () => undefined,
            onOpenDocument: async () => {
              openAttempts += 1;
              throw new Error(failureMessage);
            },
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

test("explicit rejected document IDs close only matching backend-linked PDFs", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: string[] = [];
  const closedDocumentIds: string[] = [];
  const openedDocumentIds: string[] = [];
  const viewerState = rejectedDocumentRecoveryViewerState();
  const toastMessage = t.mock.method(toast, "message", () => "toast-id");
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request.url);
    return workspacePatchErrorResponse({
      code: "chat_workspace_state_invalid",
      details: {
        document_ids: ["backend-doc", "not-open-document"],
      },
      status: 422,
    });
  };

  const renderHarness = (page: number) =>
    recoveryHarnessElement({
      onCloseDocument: (documentId) => {
        closedDocumentIds.push(documentId);
      },
      onOpenDocument: (documentId) => {
        openedDocumentIds.push(documentId);
      },
      page,
      queryClient,
      viewerState,
    });
  const view = render(renderHarness(1));
  assert.deepEqual(requests, []);

  view.rerender(renderHarness(2));
  await waitFor(
    () => {
      assert.equal(requests.length, 1);
      assert.deepEqual(closedDocumentIds, ["backend-doc"]);
      assert.equal(toastMessage.mock.callCount(), 1);
    },
    { timeout: 1500 },
  );

  assert.deepEqual(openedDocumentIds, []);
  assert.equal(closedDocumentIds.includes("other-backend-doc"), false);
  assert.equal(closedDocumentIds.includes("local-viewer-doc"), false);
});

test("explicit rejected IDs with no open match leave the viewer unchanged", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: string[] = [];
  const closedDocumentIds: string[] = [];
  const viewerState = rejectedDocumentRecoveryViewerState();
  const toastMessage = t.mock.method(toast, "message", () => "toast-id");
  const consoleError = t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request.url);
    return workspacePatchErrorResponse({
      code: "chat_workspace_state_invalid",
      details: { document_ids: ["not-open-document"] },
      status: 422,
    });
  };

  const renderHarness = (page: number) =>
    recoveryHarnessElement({
      onCloseDocument: (documentId) => {
        closedDocumentIds.push(documentId);
      },
      page,
      queryClient,
      viewerState,
    });
  const view = render(renderHarness(1));
  view.rerender(renderHarness(2));

  await waitFor(
    () => {
      assert.equal(requests.length, 1);
      assert.equal(consoleError.mock.callCount(), 1);
    },
    { timeout: 1500 },
  );
  assert.deepEqual(closedDocumentIds, []);
  assert.equal(toastMessage.mock.callCount(), 0);
});

for (const scenario of [
  {
    name: "a generic 422 follows ordinary failure handling without closing PDFs",
    code: "validation_error",
    details: { document_ids: ["backend-doc"] },
  },
  {
    name: "workspace invalid without usable document IDs follows ordinary failure handling",
    code: "chat_workspace_state_invalid",
    details: {
      documentIds: ["backend-doc"],
      document_ids: ["", 42],
    },
  },
] as const) {
  test(scenario.name, async (t) => {
    const originalFetch = globalThis.fetch;
    const queryClient = createQueryClient();
    const requests: string[] = [];
    const closedDocumentIds: string[] = [];
    const viewerState = rejectedDocumentRecoveryViewerState();
    const toastMessage = t.mock.method(toast, "message", () => "toast-id");
    const consoleError = t.mock.method(console, "error", () => undefined);
    t.after(() => {
      globalThis.fetch = originalFetch;
    });
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      requests.push(request.url);
      return workspacePatchErrorResponse({
        code: scenario.code,
        details: scenario.details,
        status: 422,
      });
    };

    const renderHarness = (page: number) =>
      recoveryHarnessElement({
        onCloseDocument: (documentId) => {
          closedDocumentIds.push(documentId);
        },
        page,
        queryClient,
        viewerState,
      });
    const view = render(renderHarness(1));
    view.rerender(renderHarness(2));

    await waitFor(
      () => {
        assert.equal(requests.length, 1);
        assert.equal(consoleError.mock.callCount(), 1);
      },
      { timeout: 1500 },
    );
    assert.deepEqual(closedDocumentIds, []);
    assert.equal(toastMessage.mock.callCount(), 0);
  });
}

test("a thread workspace 404 disables PATCH work without rejected-document recovery", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: string[] = [];
  const closedDocumentIds: string[] = [];
  const viewerState = rejectedDocumentRecoveryViewerState();
  const toastMessage = t.mock.method(toast, "message", () => "toast-id");
  const consoleError = t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request.url);
    return workspacePatchErrorResponse({
      code: "chat_thread_not_found",
      details: { document_ids: ["backend-doc"] },
      status: 404,
    });
  };

  const renderHarness = (page: number) =>
    recoveryHarnessElement({
      onCloseDocument: (documentId) => {
        closedDocumentIds.push(documentId);
      },
      page,
      queryClient,
      viewerState,
    });
  const view = render(renderHarness(1));
  view.rerender(renderHarness(2));

  await waitFor(
    () => {
      assert.equal(requests.length, 1);
      assert.equal(consoleError.mock.callCount(), 1);
    },
    { timeout: 1500 },
  );
  assert.deepEqual(closedDocumentIds, []);
  assert.equal(toastMessage.mock.callCount(), 0);

  view.rerender(renderHarness(3));
  await new Promise((resolve) => setTimeout(resolve, 600));
  assert.equal(requests.length, 1);
});
