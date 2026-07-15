import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  createElement,
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";

import type { DocumentRead } from "@/lib/api/backend";
import type { ChatThread } from "@/lib/chat/types";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import type { ThreadWorkspaceCapture } from "@/lib/workspace/thread-state";
import { queryKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import {
  PdfViewerDocumentContext,
  type PdfViewerDocumentContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-document-context";
import {
  createDeferred,
  createViewerIdentityTestResolver,
} from "@/sections/pdf-viewer/test-utils";
import { PdfWorkspaceHydrationReadinessContext } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-readiness-context";
import { usePdfWorkspaceSync } from "@/sections/pdf-viewer/workspace/use-pdf-workspace-sync";
import { installWorkspaceQueryFixture } from "@/test/workspace-query-fixture";
import { WorkspaceScopeProvider, useWorkspaceScope } from "./workspace-scope";
import { WorkspaceChatCaptureBridge } from "./reader-workspace";

const apiUrl = "http://api.test";
const projectId = "project-1";
const now = "2026-07-15T12:00:00.000Z";

type NuqsProps = Omit<ComponentProps<typeof NuqsTestingAdapter>, "children"> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsProps>;

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: now,
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: [projectId],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: now,
  };
}

function threadFixture(
  id: string,
  workspaceState: ChatThread["workspaceState"] = {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
    schemaVersion: 1,
  },
): ChatThread {
  return {
    created_at: now,
    id,
    preview: "Question",
    project_id: projectId,
    title: "Question",
    updated_at: now,
    workspaceState,
  };
}

function viewerSnapshot(
  openDocumentIds: string[],
  activeDocumentId: string | null,
  currentPageByDocument: Record<string, number>,
): PdfViewerRuntimeSnapshot {
  return {
    currentPageByDocument,
    viewerState: {
      activeDocumentId,
      documents: {},
      openDocumentIds,
    },
  };
}

type CaptureControls = {
  capture: () => ThreadWorkspaceCapture | null;
  snapshot: PdfViewerRuntimeSnapshot;
};

function CaptureBridgeHost({
  onCaptureReady,
}: {
  onCaptureReady: (capture: CaptureControls["capture"]) => void;
}) {
  const captureWorkspaceRef = useRef<
    (() => ThreadWorkspaceCapture | null) | null
  >(null);
  useLayoutEffect(() => {
    onCaptureReady(() => captureWorkspaceRef.current?.() ?? null);
  }, [onCaptureReady]);
  return (
    <WorkspaceChatCaptureBridge captureWorkspaceRef={captureWorkspaceRef} />
  );
}

function renderCaptureBridge(threadId: string | null) {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { retry: false },
      queries: { retry: false, staleTime: Infinity },
    },
  });
  const thread = threadFixture("thread-1");
  installWorkspaceQueryFixture(queryClient, {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments: [
      documentFixture("document-1"),
      documentFixture("document-2"),
    ],
    projects: [{ id: projectId, name: "Project 1" }],
    threads: [thread],
  });
  queryClient.setQueryData(queryKeys.chatThread(apiUrl, thread.id), thread);

  const searchParams = new URLSearchParams({ apiUrl, projectId });
  if (threadId) searchParams.set("threadId", threadId);
  const controls: CaptureControls = {
    capture: () => null,
    snapshot: viewerSnapshot(["viewer-1", "viewer-2"], "viewer-2", {
      "viewer-1": 3,
      "viewer-2": 7,
    }),
  };
  const installCapture = (capture: CaptureControls["capture"]) => {
    controls.capture = capture;
  };
  const documentValue: PdfViewerDocumentContextValue = {
    activateDocument: () => undefined,
    closeDocument: async () => undefined,
    currentPageByDocument: {},
    getViewerSnapshot: () => controls.snapshot,
    isDocumentOpen: () => false,
    openDocument: async () => undefined,
    openDocumentForHydration: async () => undefined,
    viewerIdentity: {
      backendDocumentIdForViewerId: (viewerDocumentId) =>
        viewerDocumentId.startsWith("viewer-")
          ? `document-${viewerDocumentId.slice("viewer-".length)}`
          : null,
      openViewerDocumentIdForBackendId: (backendDocumentId) =>
        backendDocumentId.startsWith("document-")
          ? `viewer-${backendDocumentId.slice("document-".length)}`
          : null,
    },
    viewerState: controls.snapshot.viewerState,
  };

  const view = render(
    createElement(
      OptionalChildrenNuqsTestingAdapter,
      { hasMemory: true, searchParams },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: searchParams },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(
              PdfWorkspaceHydrationReadinessContext.Provider,
              { value: `${apiUrl}:${projectId}:${threadId ?? ""}` },
              createElement(
                PdfViewerDocumentContext.Provider,
                { value: documentValue },
                createElement(CaptureBridgeHost, {
                  onCaptureReady: installCapture,
                }),
              ),
            ),
          ),
        ),
      ),
    ),
  );

  return { controls, queryClient, view };
}

for (const selectedThreadId of [null, "thread-1"] as const) {
  test(`workspace capture is live with thread scope ${selectedThreadId ?? "new-chat"}`, async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (
        selectedThreadId &&
        request.method === "GET" &&
        url.pathname === `/api/v1/chat/threads/${selectedThreadId}`
      ) {
        return Response.json(threadFixture(selectedThreadId));
      }
      return new Response("Unexpected request", { status: 500 });
    };
    const { controls, queryClient, view } =
      renderCaptureBridge(selectedThreadId);

    try {
      let capture: ThreadWorkspaceCapture | null = null;
      await waitFor(() => {
        capture = controls.capture();
        assert.ok(capture);
      });
      assert.deepEqual(capture, {
        scope: { apiUrl, projectId, threadId: selectedThreadId },
        payload: {
          activeDocumentId: "document-2",
          openDocumentIds: ["document-1", "document-2"],
          pageByDocumentId: { "document-1": 3, "document-2": 7 },
        },
      });

      controls.snapshot = viewerSnapshot([], null, {});
      act(() => {
        capture = controls.capture();
      });
      assert.deepEqual(capture, {
        scope: { apiUrl, projectId, threadId: selectedThreadId },
        payload: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    } finally {
      view.unmount();
      queryClient.clear();
      globalThis.fetch = originalFetch;
    }
  });
}

function viewerSnapshotForDocument(
  documentId: string,
  pageNumber: number,
): PdfViewerRuntimeSnapshot {
  return {
    currentPageByDocument: { [documentId]: pageNumber },
    viewerState: {
      activeDocumentId: documentId,
      documents: {
        [documentId]: createProjectViewerDocumentSnapshot({
          error: null,
          id: documentId,
          name: `${documentId}.pdf`,
          status: "loaded",
        }),
      },
      openDocumentIds: [documentId],
    },
  };
}

function createViewerRuntime(initialSnapshot: PdfViewerRuntimeSnapshot) {
  let snapshot = initialSnapshot;
  return {
    getSnapshot: () => snapshot,
    updateSnapshot: (
      update: (current: PdfViewerRuntimeSnapshot) => PdfViewerRuntimeSnapshot,
    ) => {
      snapshot = update(snapshot);
      return snapshot;
    },
  };
}

function HydratedCaptureBridgeHost({
  onCaptureReady,
  onDocumentBOpenStarted,
  releaseDocumentBOpen,
}: {
  onCaptureReady: (capture: CaptureControls["capture"]) => void;
  onDocumentBOpenStarted: () => void;
  releaseDocumentBOpen: Promise<void>;
}) {
  const scope = useWorkspaceScope();
  const [runtime] = useState(() =>
    createViewerRuntime(viewerSnapshotForDocument("document-a", 3)),
  );
  const [snapshot, setSnapshot] = useState(() => runtime.getSnapshot());
  const updateSnapshot = useCallback(
    (
      update: (current: PdfViewerRuntimeSnapshot) => PdfViewerRuntimeSnapshot,
    ) => {
      const next = runtime.updateSnapshot(update);
      setSnapshot(next);
    },
    [runtime],
  );
  const getViewerSnapshot = useCallback(() => runtime.getSnapshot(), [runtime]);
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getViewerState: () => runtime.getSnapshot().viewerState,
      }),
    [runtime],
  );
  const activateDocument = useCallback(
    (documentId: string) => {
      updateSnapshot((current) => ({
        ...current,
        viewerState: {
          ...current.viewerState,
          activeDocumentId: documentId,
        },
      }));
    },
    [updateSnapshot],
  );
  const closeDocument = useCallback(
    async (documentId: string) => {
      updateSnapshot((current) => {
        const { [documentId]: _closed, ...documents } =
          current.viewerState.documents;
        const openDocumentIds = current.viewerState.openDocumentIds.filter(
          (openDocumentId) => openDocumentId !== documentId,
        );
        const { [documentId]: _page, ...currentPageByDocument } =
          current.currentPageByDocument;
        return {
          currentPageByDocument,
          viewerState: {
            activeDocumentId:
              current.viewerState.activeDocumentId === documentId
                ? (openDocumentIds[0] ?? null)
                : current.viewerState.activeDocumentId,
            documents,
            openDocumentIds,
          },
        };
      });
    },
    [updateSnapshot],
  );
  const openDocument = useCallback(
    async (
      document: DocumentRead,
      options?: { initialPageNumber?: number },
    ) => {
      if (document.id === "document-b") {
        onDocumentBOpenStarted();
        await releaseDocumentBOpen;
      }
      updateSnapshot((current) => ({
        currentPageByDocument: {
          ...current.currentPageByDocument,
          ...(options?.initialPageNumber === undefined
            ? {}
            : { [document.id]: options.initialPageNumber }),
        },
        viewerState: {
          ...current.viewerState,
          documents: {
            ...current.viewerState.documents,
            [document.id]: createProjectViewerDocumentSnapshot({
              error: null,
              id: document.id,
              name: document.title,
              status: "loaded",
            }),
          },
          openDocumentIds: current.viewerState.openDocumentIds.includes(
            document.id,
          )
            ? current.viewerState.openDocumentIds
            : [...current.viewerState.openDocumentIds, document.id],
        },
      }));
    },
    [onDocumentBOpenStarted, releaseDocumentBOpen, updateSnapshot],
  );
  const hydrationScopeKey = `${scope.apiUrl}:${scope.activeProjectId}:${
    scope.threadId ?? ""
  }`;
  const { hydratedScopeKey } = usePdfWorkspaceSync({
    activateDocument,
    apiUrl: scope.apiUrl,
    currentPageByDocument: snapshot.currentPageByDocument,
    getViewerSnapshot,
    hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
    hydrationScopeKey,
    openDocument,
    projectDocuments: scope.projectDocuments,
    projectDocumentsReadyForWorkspaceSync:
      scope.projectDocumentsReadyForWorkspaceSync,
    projectId: scope.activeProjectId,
    selectedDocumentIds: scope.documentIds,
    setSelectedDocumentIds: () => undefined,
    threadId: scope.threadId,
    threadWorkspace: scope.selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState: snapshot.viewerState,
  });
  const documentValue = useMemo<PdfViewerDocumentContextValue>(
    () => ({
      activateDocument,
      closeDocument,
      currentPageByDocument: snapshot.currentPageByDocument,
      getViewerSnapshot,
      isDocumentOpen: (documentId) =>
        snapshot.viewerState.openDocumentIds.includes(documentId),
      openDocument,
      openDocumentForHydration: openDocument,
      viewerIdentity,
      viewerState: snapshot.viewerState,
    }),
    [
      activateDocument,
      closeDocument,
      getViewerSnapshot,
      openDocument,
      snapshot.currentPageByDocument,
      snapshot.viewerState,
      viewerIdentity,
    ],
  );

  return (
    <PdfWorkspaceHydrationReadinessContext.Provider value={hydratedScopeKey}>
      <PdfViewerDocumentContext.Provider value={documentValue}>
        <CaptureBridgeHost onCaptureReady={onCaptureReady} />
      </PdfViewerDocumentContext.Provider>
    </PdfWorkspaceHydrationReadinessContext.Provider>
  );
}

test("thread capture is unavailable until replacement-thread hydration completes", async (t) => {
  const threadA = threadFixture("thread-a", {
    activeDocumentId: "document-a",
    openDocumentIds: ["document-a"],
    pageByDocumentId: { "document-a": 3 },
    schemaVersion: 1,
  });
  const threadB = threadFixture("thread-b", {
    activeDocumentId: "document-b",
    openDocumentIds: ["document-b"],
    pageByDocumentId: { "document-b": 8 },
    schemaVersion: 1,
  });
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { retry: false },
      queries: { retry: false, staleTime: Infinity },
    },
  });
  installWorkspaceQueryFixture(queryClient, {
    activeProjectId: projectId,
    apiUrl,
    projectDocuments: [
      documentFixture("document-a"),
      documentFixture("document-b"),
    ],
    projects: [{ id: projectId, name: "Project 1" }],
    threads: [threadA, threadB],
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "GET") {
      if (url.pathname === "/api/v1/chat/threads/thread-a") {
        return Response.json(threadA);
      }
      if (url.pathname === "/api/v1/chat/threads/thread-b") {
        return Response.json(threadB);
      }
    }
    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    queryClient.clear();
    globalThis.fetch = originalFetch;
  });

  const releaseDocumentBOpen = createDeferred<void>();
  let documentBOpenStarted = false;
  const controls: CaptureControls = {
    capture: () => null,
    snapshot: viewerSnapshot([], null, {}),
  };
  const installCapture = (capture: CaptureControls["capture"]) => {
    controls.capture = capture;
  };
  const route = (threadId: string) => {
    const searchParams = new URLSearchParams({ apiUrl, projectId, threadId });
    return createElement(
      OptionalChildrenNuqsTestingAdapter,
      { hasMemory: true, searchParams },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(
          SearchParamsContext.Provider,
          { value: searchParams },
          createElement(
            WorkspaceScopeProvider,
            null,
            createElement(HydratedCaptureBridgeHost, {
              onCaptureReady: installCapture,
              onDocumentBOpenStarted: () => {
                documentBOpenStarted = true;
              },
              releaseDocumentBOpen: releaseDocumentBOpen.promise,
            }),
          ),
        ),
      ),
    );
  };

  const view = render(route("thread-a"));
  await waitFor(() => {
    assert.deepEqual(controls.capture(), {
      scope: { apiUrl, projectId, threadId: "thread-a" },
      payload: {
        activeDocumentId: "document-a",
        openDocumentIds: ["document-a"],
        pageByDocumentId: { "document-a": 3 },
      },
    });
  });

  view.rerender(route("thread-b"));
  await waitFor(() => assert.equal(documentBOpenStarted, true));
  assert.equal(controls.capture(), null);

  await act(async () => {
    releaseDocumentBOpen.resolve(undefined);
  });
  await waitFor(() => {
    assert.deepEqual(controls.capture(), {
      scope: { apiUrl, projectId, threadId: "thread-b" },
      payload: {
        activeDocumentId: "document-b",
        openDocumentIds: ["document-a", "document-b"],
        pageByDocumentId: { "document-a": 3, "document-b": 8 },
      },
    });
  });

  view.unmount();
});
