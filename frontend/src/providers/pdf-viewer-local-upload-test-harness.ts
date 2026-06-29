import { afterEach } from "node:test";
import {
  createElement,
  type Dispatch,
  type ReactElement,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";

import type {
  DocumentRead,
  ExtractionPipelineSettings,
} from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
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
// Import after upload modules so use-upload-document keeps the short Node gcTime.
import "@/test/dom-test-setup";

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

const renderedQueryClients = new Set<QueryClient>();
const renderedViews = new Set<ReturnType<typeof render>>();

afterEach(() => {
  for (const view of renderedViews) {
    view.unmount();
  }
  renderedViews.clear();
  for (const queryClient of renderedQueryClients) {
    queryClient.clear();
  }
  renderedQueryClients.clear();
});

export function renderWithQueryClient(
  queryClient: QueryClient,
  element: ReactElement,
): ReturnType<typeof render> {
  renderedQueryClients.add(queryClient);
  const view = render(
    createElement(QueryClientProvider, { client: queryClient }, element),
  );
  renderedViews.add(view);
  return view;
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

export function renderOpenLocalDocumentHarness(options: {
  getUploadProjectId?: (file: File) => Promise<string | null>;
  initialApiUrl?: string;
  initialProjectId: string;
  initialViewerReady?: boolean;
}): {
  controls: ReturnType<typeof useLocalUploadActions>;
  forgetLocalUploadDraft: (tempId: string) => void;
  getLocalUploadDrafts: () => Record<string, LocalUploadDraft>;
  getRenderCount: () => number;
  getViewerState: () => ViewerState;
  projectDocumentsInvalidated: (projectId: string) => boolean;
  queryClient: QueryClient;
  seedProjectDocuments: (projectId: string) => void;
  selectedDocumentIds: string[][];
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
} {
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const currentApiUrl = options.initialApiUrl ?? "http://api.test";
  const currentProjectId = options.initialProjectId;
  const selectedDocumentIds: string[][] = [];
  const queryClient = createUploadTestQueryClient();
  const seedProjectDocuments = (projectId: string) => {
    seedProjectDocumentsQuery(queryClient, currentApiUrl, projectId);
  };
  const projectDocumentsInvalidated = (projectId: string) =>
    isProjectDocumentsQueryInvalidated(queryClient, currentApiUrl, projectId);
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
  const syncFromManager = () => {
    setViewerState((current) => {
      const documents = { ...current.documents };
      for (const viewerDocumentId of current.openDocumentIds) {
        const document = documents[viewerDocumentId];
        if (!document) continue;
        documents[viewerDocumentId] = {
          ...document,
          status: "loaded",
          error: null,
        };
      }
      return {
        ...current,
        documents,
      };
    });
  };
  const createTrackedDocumentManager = (): DocumentManagerCapability =>
    createDocumentManager({
      getActiveDocumentId: () => viewerState.activeDocumentId,
      getDocumentOrder: () => viewerState.openDocumentIds,
      getOpenDocuments: () =>
        viewerState.openDocumentIds.map((documentId) => ({
          id: documentId,
          name: viewerState.documents[documentId]?.name,
          status: "loaded",
          error: null,
        })),
      isDocumentOpen: (documentId) =>
        viewerState.openDocumentIds.includes(documentId),
      setActiveDocument: (documentId) => {
        commitViewerState(applyViewerActiveDocument(viewerState, documentId));
      },
    });
  const initialDocManager = createTrackedDocumentManager();
  const docManagerRef = createRef<DocumentManagerCapability | null>(
    options.initialViewerReady === false ? null : initialDocManager,
  );
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useLocalUploadActions>;
  const controlsFacade: ReturnType<typeof useLocalUploadActions> = {
    openLocalDocument: (file) => controls.openLocalDocument(file),
    retryUpload: (viewerDocumentId) => controls.retryUpload(viewerDocumentId),
  };
  let renderCount = 0;
  const localUploadDraftStore = createLocalUploadDraftStore();
  const localUploadAdapter: LocalUploadAdapterPort = {
    currentDocumentOrder: () =>
      docManagerRef.current?.getDocumentOrder() ?? null,
    hasPreview: (documentId) => Boolean(viewerState.documents[documentId]),
    openPreview: async ({ fileName, openDocumentIds, tempId }) => {
      const docManager = docManagerRef.current;
      if (!docManager) {
        throw new Error("PDF viewer is still initializing.");
      }
      openLocalPreviewDocument({
        fileName,
        openDocumentIds,
        viewerDocumentId: tempId,
      });
      syncFromManager();
      return true;
    },
    removePreview: (documentId) => {
      commitViewerState(applyViewerClosedDocument(viewerState, documentId));
      syncFromManager();
    },
    resolveSelectedDocumentIds: ({
      backendDocumentIdOverrides = {},
      documentOrder: explicitDocumentOrder,
      localUploadBackendDocumentIds,
    }) => {
      const order =
        explicitDocumentOrder ?? docManagerRef.current?.getDocumentOrder();
      if (!order) {
        return null;
      }
      return order.map(
        (viewerDocumentId) =>
          backendDocumentIdOverrides[viewerDocumentId] ??
          projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            viewerDocumentId,
            { localUploadBackendDocumentIds },
          ),
      );
    },
  };
  setViewerState(viewerState);

  function Harness() {
    renderCount += 1;
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: currentApiUrl,
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId:
        options.getUploadProjectId ??
        (async () => currentProjectId || "project-1"),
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
    controls: controlsFacade,
    forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
    getLocalUploadDrafts: localUploadDraftStore.getLocalUploadDrafts,
    getRenderCount: () => renderCount,
    getViewerState: () => viewerState,
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
    selectedDocumentIds,
    setViewerState,
  };
}

export function renderRetryUploadHarness(options: {
  draftFile?: File | null;
  draftProjectId?: string | null;
  initialViewerState: ViewerState;
}): {
  controls: ReturnType<typeof useLocalUploadActions>;
  getLocalUploadDrafts: () => Record<string, LocalUploadDraft>;
  getRenderCount: () => number;
  getViewerState: () => ViewerState;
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
    openPreview: async ({ fileName, openDocumentIds, tempId }) => {
      openLocalPreviewDocument({
        fileName,
        openDocumentIds,
        viewerDocumentId: tempId,
      });
      return true;
    },
    removePreview: (documentId) => {
      commitViewerState(applyViewerClosedDocument(viewerState, documentId));
    },
    resolveSelectedDocumentIds: ({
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
  const controlsFacade: ReturnType<typeof useLocalUploadActions> = {
    openLocalDocument: (file) => controls.openLocalDocument(file),
    retryUpload: (viewerDocumentId) => controls.retryUpload(viewerDocumentId),
  };
  let renderCount = 0;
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
    renderCount += 1;
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: "http://api.test",
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId: async () => "project-1",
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
    controls: controlsFacade,
    getLocalUploadDrafts: localUploadDraftStore.getLocalUploadDrafts,
    getRenderCount: () => renderCount,
    getViewerState: () => viewerState,
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
    selectedDocumentIds,
    setViewerState,
  };
}
