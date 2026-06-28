import {
  createElement,
  type Dispatch,
  type ReactElement,
  type SetStateAction,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToString } from "react-dom/server";

import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { DocumentManagerCapability } from "./pdf-viewer/embedpdf-capabilities";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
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
        upload: { status: "error", message: "Upload failed." },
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

export function trackProjectDocumentInvalidations(
  queryClient: QueryClient,
  apiUrl: string,
): string[] {
  const invalidatedProjectDocuments: string[] = [];
  const originalInvalidateQueries =
    queryClient.invalidateQueries.bind(queryClient);
  queryClient.invalidateQueries = ((
    ...args: Parameters<QueryClient["invalidateQueries"]>
  ) => {
    const queryKey = args[0]?.queryKey;
    if (
      Array.isArray(queryKey) &&
      queryKey.length === 5 &&
      queryKey[0] === "backend" &&
      queryKey[1] === apiUrl &&
      queryKey[2] === "projects" &&
      queryKey[4] === "documents"
    ) {
      invalidatedProjectDocuments.push(String(queryKey[3]));
    }
    return originalInvalidateQueries(...args);
  }) as typeof queryClient.invalidateQueries;
  return invalidatedProjectDocuments;
}

export function renderWithQueryClient(
  queryClient: QueryClient,
  element: ReactElement,
): string {
  return renderToString(
    createElement(QueryClientProvider, { client: queryClient }, element),
  );
}

export function renderRetryUploadHarness(options: {
  draftFile?: File | null;
  getCurrentProjectId?: () => string;
  initialViewerState: ViewerState;
}): {
  controls: ReturnType<typeof useLocalUploadActions>;
  getViewerState: () => ViewerState;
  invalidatedProjectDocuments: string[];
  queryClient: QueryClient;
  selectedDocumentIds: string[][];
  setViewerState: Dispatch<SetStateAction<ViewerState>>;
} {
  let viewerState = options.initialViewerState;
  const viewerDocumentsRef = createRef(viewerState.documents);
  const syncViewerStoreRefs = () => {
    viewerState = useWorkspaceStateStore.getState().viewerState;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
    useWorkspaceStateStore.setState({ viewerState });
  };
  const selectedDocumentIds: string[][] = [];
  const queryClient = createUploadTestQueryClient();
  const invalidatedProjectDocuments = trackProjectDocumentInvalidations(
    queryClient,
    "http://api.test",
  );
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let controls!: ReturnType<typeof useLocalUploadActions>;
  useWorkspaceStateStore.setState({
    localUploadsById: {},
  });
  setViewerState(viewerState);
  const retryDraftFile =
    options.draftFile === undefined
      ? new File(["pdf"], "Local.pdf", { type: "application/pdf" })
      : options.draftFile;
  useWorkspaceStateStore.setState({
    localUploadsById:
      retryDraftFile === null
        ? {}
        : {
            "viewer-temp": {
              tempId: "viewer-temp",
              fileName: retryDraftFile.name,
              file: retryDraftFile,
              projectId: "project-1",
            },
          },
  });
  setViewerState(options.initialViewerState);

  function Harness() {
    const docManager = createDocumentManager({
      getActiveDocumentId: () => viewerState.activeDocumentId,
      getDocumentOrder: () => viewerState.openDocumentIds,
      isDocumentOpen: (documentId) =>
        viewerState.openDocumentIds.includes(documentId),
    });
    controls = useLocalUploadActions({
      apiUrl: "http://api.test",
      activateProject: () => {},
      bufferCacheRef: createRef(new Map<string, ArrayBuffer>()),
      createProject: async () =>
        ({ id: "project-1", name: "project-1" }) as ProjectRead,
      docManagerRef: createRef(docManager),
      extractionSettings,
      getAdapterGeneration: () => 1,
      getCurrentProjectId: options.getCurrentProjectId ?? (() => "project-1"),
      isAdapterGenerationCurrent: () => true,
      projectId: "project-1",
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      syncFromManager: syncViewerStoreRefs,
      syncViewerStoreRefs,
      viewerDocumentsRef,
      waitForDocumentManager: async () => docManager,
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));
  return {
    controls,
    getViewerState: () => viewerState,
    invalidatedProjectDocuments,
    queryClient,
    selectedDocumentIds,
    setViewerState,
  };
}
