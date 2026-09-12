import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  useCallback,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { type PdfViewerAdapterRuntimeValue } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { PdfViewerAdapterProvider } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-provider";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import { PdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import { PdfViewerUploadRuntimeProviders } from "@/sections/pdf-viewer/upload/pdf-viewer-upload-runtime";
import type { PdfViewerUploadContextValue } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import {
  WorkspaceNavigationProvider,
  useWorkspaceNavigation,
} from "@/sections/workspace/workspace-navigation";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import {
  WorkspaceArtifactProvider,
  useWorkspaceArtifact,
} from "@/sections/workspace/workspace-artifact-context";
import { PdfViewerWorkspaceRuntime } from "./pdf-viewer-workspace-runtime";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_A = canonicalThreadId("thread-a");
const THREAD_B = canonicalThreadId("thread-b");
const NOW = "2026-07-19T12:00:00.000Z";
const SCOPE_A: VisibleWorkspaceScope = {
  projectId: PROJECT_ID,
  threadId: THREAD_A,
};
const SCOPE_B: VisibleWorkspaceScope = {
  projectId: PROJECT_ID,
  threadId: THREAD_B,
};
const UPLOAD_FACADE: PdfViewerUploadContextValue = {
  localUploadRowStateByViewerId: {},
  importLocalDocument: async () => undefined,
  retryUpload: () => undefined,
};

type CaptureWorkspaceRef = ReturnType<typeof useWorkspaceCaptureRef>;
type Navigation = ReturnType<typeof useWorkspaceNavigation>;

function createQueryClient(): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  queryClient.setQueryData(queryKeys.projects(), [
    { id: PROJECT_ID, name: "Project 1" },
  ]);
  queryClient.setQueryData(queryKeys.projectDocuments(PROJECT_ID), [
    documentFixture("doc-a"),
    documentFixture("doc-a-stale"),
    documentFixture("doc-b"),
  ]);
  return queryClient;
}

function threadFixture(
  id: string,
  workspaceState: ChatThread["workspaceState"],
): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: PROJECT_ID,
    title: id,
    updated_at: NOW,
    workspaceState,
  };
}

function replaceSnapshotDocument(
  current: PdfViewerRuntimeSnapshot,
  document: ProjectDocumentSummaryRead,
  initialPageNumber: number | undefined,
): PdfViewerRuntimeSnapshot {
  return {
    currentPageByDocument:
      initialPageNumber === undefined
        ? current.currentPageByDocument
        : {
            ...current.currentPageByDocument,
            [document.id]: initialPageNumber,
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
      openDocumentIds: current.viewerState.openDocumentIds.includes(document.id)
        ? current.viewerState.openDocumentIds
        : [...current.viewerState.openDocumentIds, document.id],
    },
  };
}

function FakePdfAdapterRuntime({
  children,
  onOpenDocument,
}: {
  children: ReactNode;
  onOpenDocument: (documentId: string) => Promise<void>;
}) {
  const [snapshot, setSnapshot] = useState<PdfViewerRuntimeSnapshot>({
    currentPageByDocument: {},
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });
  const snapshotRef = useRef(snapshot);
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const replaceSnapshot = useCallback(
    (
      update: (current: PdfViewerRuntimeSnapshot) => PdfViewerRuntimeSnapshot,
    ) => {
      const next = update(snapshotRef.current);
      snapshotRef.current = next;
      setSnapshot(next);
    },
    [],
  );
  const openBackendDocument = useCallback(
    async (
      document: ProjectDocumentSummaryRead,
      options?: { autoActivate?: boolean; initialPageNumber?: number },
    ) => {
      await onOpenDocument(document.id);
      replaceSnapshot((current) =>
        replaceSnapshotDocument(current, document, options?.initialPageNumber),
      );
    },
    [onOpenDocument, replaceSnapshot],
  );
  const adapter = useMemo<PdfViewerAdapterRuntimeValue>(
    () => ({
      annotationCapabilityRevision: 0,
      annotationAutosavePort: {
        getAutosaveHandle: () => null,
        registerFlushHandler: () => () => undefined,
      },
      actions: {
        activateDocument: (documentId) => {
          replaceSnapshot((current) => ({
            ...current,
            viewerState: {
              ...current.viewerState,
              activeDocumentId: documentId,
            },
          }));
        },
        closeDocument: async () => undefined,
        isDocumentOpen: (documentId) =>
          snapshotRef.current.viewerState.openDocumentIds.includes(documentId),
        openBackendDocument,
        openBackendDocumentForHydration: openBackendDocument,
        openDocument: openBackendDocument,
        openLocalBuffer: async ({ tempId }) => tempId,
      },
      citationHighlightPort: {
        activateViewerDocument: () => false,
        isViewerDocumentAvailable: () => false,
        scrollToPage: () => undefined,
      },
      geometry: {
        getPageContentBounds: () => null,
        getPageRectContentPosition: () => null,
        getVisiblePageNumbers: () => [],
        getViewerLayoutElements: () => null,
        getViewerLayoutMutationTarget: () => null,
        subscribeToPdfViewportChanges: () => () => undefined,
      },
      selectionPort: { clearNativeSelection: () => false },
      selectors: {
        getCurrentPageByDocument: () =>
          snapshotRef.current.currentPageByDocument,
        getViewerSnapshot: () => snapshotRef.current,
        getViewerState: () => snapshotRef.current.viewerState,
      },
      snapshot,
      transientAnnotationPort: {
        createAnnotation: () => false,
        purgeAnnotation: () => false,
      },
      viewerMount: {
        enabled: false,
        mountKey: "workspace-runtime-test",
        onViewerReady: () => undefined,
        viewerRef,
      },
    }),
    [openBackendDocument, replaceSnapshot, snapshot, viewerRef],
  );

  return (
    <PdfViewerAdapterProvider value={adapter}>
      {children}
    </PdfViewerAdapterProvider>
  );
}

function RuntimeProbe({
  onCaptureRef,
  onNavigation,
}: {
  onCaptureRef: (captureRef: CaptureWorkspaceRef) => void;
  onNavigation: (navigation: Navigation) => void;
}) {
  const captureRef = useWorkspaceCaptureRef();
  const navigation = useWorkspaceNavigation();
  const { openArtifact, selectedArtifact } = useWorkspaceArtifact();

  useLayoutEffect(() => {
    onCaptureRef(captureRef);
    onNavigation(navigation);
  }, [captureRef, navigation, onCaptureRef, onNavigation]);

  return (
    <>
      <button
        onClick={() =>
          openArtifact({
            projectId: PROJECT_ID,
            artifactId: "notes",
            filename: "notes.md",
          })
        }
      >
        Open artifact
      </button>
      <output>{selectedArtifact?.filename ?? "PDF"}</output>
    </>
  );
}

function RuntimeHarness({
  initialSearchParams,
  onCaptureRef,
  onNavigation,
  onOpenDocument,
  queryClient,
}: {
  initialSearchParams: string;
  onCaptureRef: (captureRef: CaptureWorkspaceRef) => void;
  onNavigation: (navigation: Navigation) => void;
  onOpenDocument: (documentId: string) => Promise<void>;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const onUrlUpdate = useCallback((event: UrlUpdateEvent) => {
    setSearchParams(new URLSearchParams(event.searchParams));
  }, []);

  return (
    <OptionalChildrenNuqsTestingAdapter
      hasMemory
      onUrlUpdate={onUrlUpdate}
      searchParams={searchParams}
    >
      <QueryClientProvider client={queryClient}>
        <SearchParamsContext.Provider value={searchParams}>
          <WorkspaceScopeProvider>
            <WorkspaceNavigationProvider>
              <FakePdfAdapterRuntime onOpenDocument={onOpenDocument}>
                <PdfViewerUploadRuntimeProviders
                  localUploadBackendDocumentIds={{}}
                  uploadFacade={UPLOAD_FACADE}
                >
                  <WorkspaceArtifactProvider projectId={PROJECT_ID}>
                    <PdfViewerIdentityRuntime>
                      <PdfViewerWorkspaceRuntime>
                        <RuntimeProbe
                          onCaptureRef={onCaptureRef}
                          onNavigation={onNavigation}
                        />
                      </PdfViewerWorkspaceRuntime>
                    </PdfViewerIdentityRuntime>
                  </WorkspaceArtifactProvider>
                </PdfViewerUploadRuntimeProviders>
              </FakePdfAdapterRuntime>
            </WorkspaceNavigationProvider>
          </WorkspaceScopeProvider>
        </SearchParamsContext.Provider>
      </QueryClientProvider>
    </OptionalChildrenNuqsTestingAdapter>
  );
}

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

test("runtime publishes capture only for its current hydrated workspace scope", async (t) => {
  const previousWorkspaceState = useWorkspaceStateStore.getState();
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const initialAOpen = deferred();
  const staleAOpen = deferred();
  const bOpen = deferred();
  const openStarted: string[] = [];
  const runtime: {
    captureRef: CaptureWorkspaceRef | null;
    navigation: Navigation | null;
  } = { captureRef: null, navigation: null };
  const initialThreadA = threadFixture(THREAD_A, {
    activeDocumentId: "doc-a",
    openDocumentIds: ["doc-a"],
    pageByDocumentId: { "doc-a": 2 },
  });
  const replacementThreadA = threadFixture(THREAD_A, {
    activeDocumentId: "doc-a-stale",
    openDocumentIds: ["doc-a", "doc-a-stale"],
    pageByDocumentId: { "doc-a": 2, "doc-a-stale": 4 },
  });
  const threadB = threadFixture(THREAD_B, {
    activeDocumentId: "doc-b",
    openDocumentIds: ["doc-b"],
    pageByDocumentId: { "doc-b": 7 },
  });

  useWorkspaceStateStore.setState({
    activeProjectId: PROJECT_ID,
    projects: {},
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const path = new URL(request.url).pathname;
    if (request.method === "GET" && path.endsWith(`/threads/${THREAD_A}`)) {
      return Response.json(initialThreadA);
    }
    if (request.method === "GET" && path.endsWith(`/threads/${THREAD_B}`)) {
      return Response.json(threadB);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
    useWorkspaceStateStore.setState({
      activeProjectId: previousWorkspaceState.activeProjectId,
      projects: previousWorkspaceState.projects,
    });
  });

  const openDocument = async (documentId: string) => {
    openStarted.push(documentId);
    const gate = {
      "doc-a": initialAOpen.promise,
      "doc-a-stale": staleAOpen.promise,
      "doc-b": bOpen.promise,
    }[documentId];
    assert.ok(gate);
    await gate;
  };
  const view = render(
    <RuntimeHarness
      initialSearchParams={new URLSearchParams({
        apiUrl: API_URL,
        assistantId: "assistant",
        projectId: PROJECT_ID,
        threadId: THREAD_A,
      }).toString()}
      onCaptureRef={(nextCaptureRef) => {
        runtime.captureRef = nextCaptureRef;
      }}
      onNavigation={(nextNavigation) => {
        runtime.navigation = nextNavigation;
      }}
      onOpenDocument={openDocument}
      queryClient={queryClient}
    />,
  );
  t.after(() => view.unmount());

  await waitFor(() => {
    assert.deepEqual(openStarted, ["doc-a"]);
    assert.ok(runtime.captureRef);
    assert.equal(runtime.captureRef.current, null);
  });

  fireEvent.click(view.getByRole("button", { name: "Open artifact" }));

  await act(async () => {
    initialAOpen.resolve();
    await initialAOpen.promise;
  });
  await waitFor(() => {
    assert.deepEqual(runtime.captureRef?.current?.(), {
      scope: SCOPE_A,
      payload: {
        activeDocumentId: "doc-a",
        openDocumentIds: ["doc-a"],
        pageByDocumentId: { "doc-a": 2 },
      },
    });
  });
  assert.equal(view.getByRole("status").textContent, "notes.md");

  act(() => {
    queryClient.setQueryData(
      queryKeys.chatThread(THREAD_A),
      replacementThreadA,
    );
  });
  await waitFor(() => {
    assert.deepEqual(openStarted, ["doc-a", "doc-a-stale"]);
    assert.equal(runtime.captureRef?.current, null);
  });

  const currentNavigation = runtime.navigation;
  assert.ok(currentNavigation);
  await act(async () => {
    await currentNavigation.selectProjectThread(PROJECT_ID, THREAD_B);
  });
  assert.equal(runtime.captureRef?.current, null);

  await act(async () => {
    staleAOpen.resolve();
    await staleAOpen.promise;
  });
  await waitFor(() => {
    assert.deepEqual(openStarted, ["doc-a", "doc-a-stale", "doc-b"]);
    assert.equal(runtime.captureRef?.current, null);
  });

  await act(async () => {
    bOpen.resolve();
    await bOpen.promise;
  });
  await waitFor(() => {
    assert.deepEqual(runtime.captureRef?.current?.(), {
      scope: SCOPE_B,
      payload: {
        activeDocumentId: "doc-b",
        openDocumentIds: ["doc-a", "doc-a-stale", "doc-b"],
        pageByDocumentId: {
          "doc-a": 2,
          "doc-a-stale": 4,
          "doc-b": 7,
        },
      },
    });
  });
});
