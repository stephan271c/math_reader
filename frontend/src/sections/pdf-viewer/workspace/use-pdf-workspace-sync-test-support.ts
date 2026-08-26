import "@/test/dom-test-setup";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import assert from "node:assert/strict";
import { createElement, useEffect, useRef, useState } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { PdfWorkspaceHydrationDesiredState } from "./pdf-workspace-hydration-coordinator";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "./pdf-workspace-hydration-failure-surface";
import {
  usePdfWorkspaceHydrationDesiredState,
  usePdfWorkspaceSync,
} from "./use-pdf-workspace-sync";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const PROJECT_SCOPE: VisibleWorkspaceScope = {
  projectId: PROJECT_ID,
  threadId: null,
};
const THREAD_SCOPE: VisibleWorkspaceScope = {
  ...PROJECT_SCOPE,
  threadId: THREAD_ID,
};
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
  currentPageByDocument = DEFAULT_CURRENT_PAGE_BY_DOCUMENT,
  initialViewerState = viewerStateWithCapturedThreadWorkspace(),
  hasDocumentIdsQuery = false,
  onHydrationFailureView,
  onHydratedScope,
  onOpenDocument,
  onViewerState,
  projectDocuments = [documentFixture("backend-doc")],
  projectDocumentsReadyForWorkspaceSync = true,
  scope = THREAD_SCOPE,
  selectedDocumentIds = [],
  setSelectedDocumentIds = () => undefined,
  threadWorkspace = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  },
  threadWorkspaceLoaded = true,
  viewerStateOverride,
}: {
  currentPageByDocument?: Record<string, number>;
  hasDocumentIdsQuery?: boolean;
  initialViewerState?: ViewerState;
  onHydrationFailureView?: (
    failure: PdfWorkspaceHydrationFailureView | null,
  ) => void;
  onHydratedScope?: (scope: VisibleWorkspaceScope | null) => void;
  onOpenDocument: (
    documentId: string,
    options?: { autoActivate?: boolean; initialPageNumber?: number },
  ) => unknown;
  onViewerState?: (viewerState: ViewerState) => void;
  projectDocuments?: ProjectDocumentSummaryRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  scope?: VisibleWorkspaceScope;
  selectedDocumentIds?: string[];
  setSelectedDocumentIds?: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => void | Promise<void>;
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
  // eslint-disable-next-line react-hooks/refs -- resolver callbacks read the ref only when sync effects invoke them.
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerStateOverride ?? viewerStateRef.current,
  });

  useEffect(() => {
    onViewerState?.(viewerStateForSync);
  }, [onViewerState, viewerStateForSync]);

  const { hydratedScope, hydrationFailure } = usePdfWorkspaceSync({
    activateDocument: (documentId) => {
      const nextState = {
        ...viewerStateRef.current,
        activeDocumentId: documentId,
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
    },
    apiUrl: API_URL,
    currentPageByDocument: currentPageByDocumentForSync,
    getViewerSnapshot: () => ({
      viewerState: viewerStateOverride ?? viewerStateRef.current,
      currentPageByDocument: viewerStateOverride
        ? currentPageByDocument
        : pageByViewerDocumentRef.current,
    }),
    hasDocumentIdsQuery,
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
    scope,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadWorkspace,
    threadWorkspaceLoaded,
    viewerIdentity,
    viewerState: viewerStateForSync,
  });
  useEffect(() => {
    onHydrationFailureView?.(hydrationFailure);
  }, [hydrationFailure, onHydrationFailureView]);
  useEffect(() => {
    onHydratedScope?.(hydratedScope);
  }, [hydratedScope, onHydratedScope]);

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
  };
}

type HydrationDesiredStateHarnessProps = {
  hasDocumentIdsQuery?: boolean;
  onDesiredState: (state: PdfWorkspaceHydrationDesiredState) => void;
  onSummaryLookupFailure?: (
    failure: PdfWorkspaceHydrationFailureView | null,
  ) => void;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  scope?: VisibleWorkspaceScope;
  selectedDocumentIds?: string[];
  threadWorkspace?: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded?: boolean;
};

function HydrationDesiredStateProbe({
  hasDocumentIdsQuery = false,
  onDesiredState,
  onSummaryLookupFailure,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync = true,
  scope = PROJECT_SCOPE,
  selectedDocumentIds = [],
  threadWorkspace = null,
  threadWorkspaceLoaded = true,
}: HydrationDesiredStateHarnessProps) {
  const { desiredState, summaryLookupFailure } =
    usePdfWorkspaceHydrationDesiredState({
      apiUrl: API_URL,
      hasDocumentIdsQuery,
      projectDocuments,
      projectDocumentsReadyForWorkspaceSync,
      scope,
      selectedDocumentIds,
      threadWorkspace,
      threadWorkspaceLoaded,
    });

  useEffect(() => {
    onDesiredState(desiredState);
  }, [desiredState, onDesiredState]);
  useEffect(() => {
    onSummaryLookupFailure?.(summaryLookupFailure);
  }, [onSummaryLookupFailure, summaryLookupFailure]);

  return null;
}

function HydrationDesiredStateHarness(
  props: HydrationDesiredStateHarnessProps,
) {
  const [queryClient] = useState(createQueryClient);
  return createElement(
    QueryClientProvider,
    { client: queryClient },
    createElement(HydrationDesiredStateProbe, props),
  );
}

function requireHydrationTarget(
  desiredState: PdfWorkspaceHydrationDesiredState | undefined,
): Extract<PdfWorkspaceHydrationDesiredState, { kind: "target" }> {
  assert.ok(desiredState);
  assert.equal(desiredState.kind, "target");
  if (desiredState.kind !== "target") {
    throw new Error("Expected a hydration target.");
  }
  return desiredState;
}

export {
  API_URL,
  createQueryClient,
  DEFAULT_CURRENT_PAGE_BY_DOCUMENT,
  HydrationDesiredStateHarness,
  PROJECT_ID,
  PROJECT_SCOPE,
  requireHydrationFailureView,
  requireHydrationTarget,
  SyncHarness,
  THREAD_ID,
  THREAD_SCOPE,
  viewerStateWithCapturedThreadWorkspace,
  workspaceState,
};
