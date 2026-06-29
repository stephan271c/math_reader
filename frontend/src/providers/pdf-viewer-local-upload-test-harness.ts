import {
  createElement,
  type Dispatch,
  type ReactElement,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToString } from "react-dom/server";

import type {
  DocumentRead,
  ExtractionPipelineSettings,
} from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  upsertViewerDocument,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import type { LocalUploadDraft } from "@/sections/pdf-viewer/upload/local-upload-types";
import type { LocalUploadAdapterPort } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import type { DocumentManagerCapability } from "./pdf-viewer/embedpdf-capabilities";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import {
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
} from "./pdf-viewer/viewer-runtime-state";
import { createRef } from "./pdf-viewer-test-utils";

export function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

export function retryableLocalUploadState(): ViewerState {
  return {
    activeDocumentId: "viewer-temp",
    openDocumentIds: ["viewer-temp"],
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        viewerId: "viewer-temp",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

export function createUploadTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

export function seedProjectDocumentsQuery(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
  documents: DocumentRead[] = [],
): void {
  queryClient.setQueryData(
    queryKeys.projectDocuments(apiUrl, projectId),
    documents,
  );
}

export function isProjectDocumentsQueryInvalidated(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
): boolean {
  return (
    queryClient.getQueryState(queryKeys.projectDocuments(apiUrl, projectId))
      ?.isInvalidated ?? false
  );
}

export function renderWithQueryClient(
  queryClient: QueryClient,
  element: ReactElement,
): string {
  return renderToString(
    createElement(QueryClientProvider, { client: queryClient }, element),
  );
}

export function createLocalUploadDraftStore(
  initialDrafts: Record<string, LocalUploadDraft> = {},
) {
  let drafts = initialDrafts;
  const ref = createRef(drafts);
  const commit = (next: Record<string, LocalUploadDraft>) => {
    drafts = next;
    ref.current = next;
  };

  return {
    forgetLocalUploadDraft: (tempId: string) => {
      const next = { ...drafts };
      delete next[tempId];
      commit(next);
    },
    getLocalUploadDrafts: () => drafts,
    localUploadDraftsRef: ref,
    rememberLocalUploadDraft: (draft: LocalUploadDraft) => {
      commit({ ...drafts, [draft.tempId]: draft });
    },
    updateLocalUploadDraft: (
      tempId: string,
      patch: Partial<
        Pick<LocalUploadDraft, "backendDocumentId" | "fileName" | "projectId">
      >,
    ) => {
      const draft = drafts[tempId];
      if (!draft) return;
      commit({ ...drafts, [tempId]: { ...draft, ...patch } });
    },
  };
}

export function renderRetryUploadHarness(options: {
  draftFile?: File | null;
  draftProjectId?: string | null;
  initialViewerState: ViewerState;
}): {
  controls: ReturnType<typeof useLocalUploadActions>;
  getViewerState: () => ViewerState;
  getLocalUploadDrafts: () => Record<string, LocalUploadDraft>;
  projectDocumentsInvalidated: (projectId?: string) => boolean;
  queryClient: QueryClient;
  seedProjectDocuments: (
    projectId?: string,
    documents?: DocumentRead[],
  ) => void;
  selectedDocumentIds: string[][];
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
} {
  let viewerState = options.initialViewerState;
  const viewerDocumentsRef = createRef(viewerState.documents);
  const syncViewerRefs = () => {
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    commitViewerState(
      typeof action === "function" ? action(viewerState) : action,
    );
  };
  const openAdapterDocumentSnapshot = (
    document: ViewerDocumentSession,
    documentIds: string[],
  ) => {
    const openDocumentIds = [...new Set(documentIds)];
    if (!openDocumentIds.includes(document.id)) {
      openDocumentIds.push(document.id);
    }
    commitViewerState(
      applyViewerDocumentOrder(
        upsertViewerDocument(viewerState, document),
        openDocumentIds,
      ),
    );
  };
  const openLocalPreviewDocument = ({
    fileName,
    openDocumentIds,
    viewerDocumentId,
  }: {
    viewerDocumentId: string;
    fileName: string;
    openDocumentIds: string[];
  }) => {
    openAdapterDocumentSnapshot(
      createLocalUploadViewerDocumentSnapshot({
        viewerId: viewerDocumentId,
        name: fileName,
        status: "loading",
        error: null,
      }),
      openDocumentIds,
    );
    commitViewerState(applyViewerActiveDocument(viewerState, viewerDocumentId));
  };
  const selectedDocumentIds: string[][] = [];
  const localUploadAdapter: LocalUploadAdapterPort = {
    currentDocumentOrder: () => viewerState.openDocumentIds,
    hasPreview: (documentId) => Boolean(viewerState.documents[documentId]),
    openPreview: openLocalPreviewDocument,
    openPreviewBuffer: async () => true,
    removePreview: (documentId) => {
      commitViewerState(applyViewerClosedDocument(viewerState, documentId));
    },
    resolveSelection: ({
      backendDocumentIdOverrides = {},
      documentOrder,
      localUploadBackendDocumentIds,
    }) =>
      (documentOrder ?? viewerState.openDocumentIds).map(
        (documentId) =>
          backendDocumentIdOverrides[documentId] ??
          localUploadBackendDocumentIds[documentId] ??
          documentId,
      ),
  };
  const queryClient = createUploadTestQueryClient();
  const seedProjectDocuments = (
    projectId = "project-1",
    documents: DocumentRead[] = [],
  ) => {
    seedProjectDocumentsQuery(
      queryClient,
      "http://api.test",
      projectId,
      documents,
    );
  };
  const projectDocumentsInvalidated = (projectId = "project-1") =>
    isProjectDocumentsQueryInvalidated(
      queryClient,
      "http://api.test",
      projectId,
    );
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useLocalUploadActions>;
  setViewerState(viewerState);
  const retryDraftFile =
    options.draftFile === undefined
      ? new File(["pdf"], "Local.pdf", { type: "application/pdf" })
      : options.draftFile;
  const localUploadDraftStore = createLocalUploadDraftStore(
    retryDraftFile === null
      ? {}
      : {
          "viewer-temp": {
            tempId: "viewer-temp",
            fileName: retryDraftFile.name,
            file: retryDraftFile,
            projectId: options.draftProjectId ?? "project-1",
          },
        },
  );
  setViewerState(options.initialViewerState);
  seedProjectDocuments();

  function Harness() {
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: "http://api.test",
      ensureUploadProject: async () => "project-1",
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));
  return {
    controls,
    getLocalUploadDrafts: localUploadDraftStore.getLocalUploadDrafts,
    getViewerState: () => viewerState,
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
    selectedDocumentIds,
    setViewerState,
  };
}
