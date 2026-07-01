import { afterEach } from "node:test";
import { createElement, type ReactElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";

import type {
  DocumentRead,
  ExtractionPipelineSettings,
} from "@/lib/backend-api";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import {
  createLocalUploadViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { createRef } from "@/sections/pdf-viewer/test-utils";
import type {
  LocalUploadDraft,
  LocalUploadListStateByTempId,
  UploadDocumentMutationSnapshot,
} from "@/sections/pdf-viewer/upload/local-upload-types";
import { isUploadDocumentMutationVariables } from "@/sections/pdf-viewer/upload/local-upload-types";
import type { LocalUploadAdapterPort } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import { useLocalUploadActions } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import { deriveLocalUploadListStateByTempId } from "@/sections/pdf-viewer/upload/use-local-upload-list-state";
// Import after upload modules so use-upload-document keeps the short Node gcTime.
import "@/test/dom-test-setup";

export interface LocalUploadPreviewState {
  activePreviewId: string | null;
  previewIds: string[];
  previewsById: Record<string, { file: File; fileName: string }>;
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

export function projectDocumentIds(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
): string[] | undefined {
  return queryClient
    .getQueryData<DocumentRead[]>(queryKeys.projectDocuments(apiUrl, projectId))
    ?.map((document) => document.id);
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

function createEmptyPreviewState(): LocalUploadPreviewState {
  return {
    activePreviewId: null,
    previewIds: [],
    previewsById: {},
  };
}

function previewStateToViewerState(
  previewState: LocalUploadPreviewState,
): ViewerState {
  return {
    activeDocumentId: previewState.activePreviewId,
    openDocumentIds: previewState.previewIds,
    documents: Object.fromEntries(
      previewState.previewIds.map((previewId) => [
        previewId,
        createLocalUploadViewerDocumentSnapshot({
          viewerId: previewId,
          name: previewState.previewsById[previewId]?.fileName,
          status: "loaded",
          error: null,
        }),
      ]),
    ),
  };
}

function isDocumentRead(value: unknown): value is DocumentRead {
  return (
    typeof value === "object" &&
    value !== null &&
    "id" in value &&
    typeof value.id === "string"
  );
}

function uploadMutationSnapshots(
  queryClient: QueryClient,
  apiUrl: string,
): UploadDocumentMutationSnapshot[] {
  return queryClient
    .getMutationCache()
    .findAll({ mutationKey: mutationKeys.uploadDocument(apiUrl) })
    .map((mutation) => ({
      data: isDocumentRead(mutation.state.data)
        ? mutation.state.data
        : undefined,
      error:
        mutation.state.error === null ||
        mutation.state.error === undefined ||
        mutation.state.error instanceof Error
          ? mutation.state.error
          : undefined,
      status: mutation.state.status,
      variables: isUploadDocumentMutationVariables(mutation.state.variables)
        ? mutation.state.variables
        : undefined,
    }));
}

export function previewIdByFileName(
  previewState: LocalUploadPreviewState,
  fileName: string,
): string | null {
  return (
    previewState.previewIds.find(
      (previewId) =>
        previewState.previewsById[previewId]?.fileName === fileName,
    ) ?? null
  );
}

export function renderLocalUploadActionsHarness(options: {
  getUploadProjectId?: (file: File) => Promise<string | null>;
  initialApiUrl?: string;
  initialProjectId: string;
  initialViewerReady?: boolean;
  localPreviewOpenError?: Error;
  localPreviewVisible?: boolean;
}) {
  const currentApiUrl = options.initialApiUrl ?? "http://api.test";
  const currentProjectId = options.initialProjectId;
  const queryClient = createUploadTestQueryClient();
  const seedProjectDocuments = (projectId: string) => {
    seedProjectDocumentsQuery(queryClient, currentApiUrl, projectId);
  };
  const projectDocumentsInvalidated = (projectId: string) =>
    isProjectDocumentsQueryInvalidated(queryClient, currentApiUrl, projectId);
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let previewState = createEmptyPreviewState();
  let viewerReady = options.initialViewerReady !== false;
  let controls!: ReturnType<typeof useLocalUploadActions>;
  const controlsFacade: ReturnType<typeof useLocalUploadActions> = {
    openLocalDocument: (file) => controls.openLocalDocument(file),
    retryUpload: (viewerDocumentId) => controls.retryUpload(viewerDocumentId),
  };
  const localUploadDraftStore = createLocalUploadDraftStore();
  const getLocalUploadListState = (): LocalUploadListStateByTempId =>
    deriveLocalUploadListStateByTempId({
      localUploadDraftsByTempId:
        localUploadDraftStore.localUploadDraftsRef.current,
      mutationSnapshots: uploadMutationSnapshots(queryClient, currentApiUrl),
      viewerState: previewStateToViewerState(previewState),
    });
  const localUploadAdapter: LocalUploadAdapterPort = {
    hasPreview: (documentId) => previewState.previewIds.includes(documentId),
    openPreview: async ({ file, fileName, tempId }) => {
      if (options.localPreviewOpenError) {
        throw options.localPreviewOpenError;
      }
      if (!viewerReady) {
        throw new Error("PDF viewer is still initializing.");
      }
      if (options.localPreviewVisible === false) {
        return;
      }
      previewState = {
        activePreviewId: tempId,
        previewIds: [...previewState.previewIds, tempId],
        previewsById: {
          ...previewState.previewsById,
          [tempId]: { file, fileName },
        },
      };
    },
  };

  function Harness() {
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
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));

  return {
    closePreview: (previewId: string) => {
      const nextPreviews = { ...previewState.previewsById };
      delete nextPreviews[previewId];
      const previewIds = previewState.previewIds.filter(
        (id) => id !== previewId,
      );
      previewState = {
        activePreviewId:
          previewState.activePreviewId === previewId
            ? (previewIds.at(-1) ?? null)
            : previewState.activePreviewId,
        previewIds,
        previewsById: nextPreviews,
      };
    },
    controls: controlsFacade,
    forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
    getLocalUploadListState,
    getPreviewState: () => previewState,
    projectDocumentIds: (projectId: string) =>
      projectDocumentIds(queryClient, currentApiUrl, projectId),
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
    setViewerReady: (ready: boolean) => {
      viewerReady = ready;
    },
  };
}

export function renderRetryUploadHarness(options: {
  draftFile?: File | null;
  draftProjectId?: string | null;
  previewId?: string;
}) {
  const previewId = options.previewId ?? "viewer-temp";
  const retryDraftFile =
    options.draftFile === undefined
      ? new File(["pdf"], "Local.pdf", { type: "application/pdf" })
      : options.draftFile;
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
  const localUploadDraftStore = createLocalUploadDraftStore(
    retryDraftFile === null
      ? {}
      : {
          [previewId]: {
            tempId: previewId,
            fileName: retryDraftFile.name,
            file: retryDraftFile,
            projectId: options.draftProjectId ?? "project-1",
          },
        },
  );
  let previewState: LocalUploadPreviewState =
    retryDraftFile === null
      ? createEmptyPreviewState()
      : {
          activePreviewId: previewId,
          previewIds: [previewId],
          previewsById: {
            [previewId]: {
              file: retryDraftFile,
              fileName: retryDraftFile.name,
            },
          },
        };
  let controls!: ReturnType<typeof useLocalUploadActions>;
  const controlsFacade: ReturnType<typeof useLocalUploadActions> = {
    openLocalDocument: (file) => controls.openLocalDocument(file),
    retryUpload: (viewerDocumentId) => controls.retryUpload(viewerDocumentId),
  };
  const localUploadAdapter: LocalUploadAdapterPort = {
    hasPreview: (documentId) => previewState.previewIds.includes(documentId),
    openPreview: async ({ file, fileName, tempId }) => {
      previewState = {
        activePreviewId: tempId,
        previewIds: [...previewState.previewIds, tempId],
        previewsById: {
          ...previewState.previewsById,
          [tempId]: { file, fileName },
        },
      };
    },
  };
  seedProjectDocuments();
  const getLocalUploadListState = (): LocalUploadListStateByTempId =>
    deriveLocalUploadListStateByTempId({
      localUploadDraftsByTempId:
        localUploadDraftStore.localUploadDraftsRef.current,
      mutationSnapshots: uploadMutationSnapshots(queryClient, "http://api.test"),
      viewerState: previewStateToViewerState(previewState),
    });

  function Harness() {
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: "http://api.test",
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId: async () => "project-1",
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));
  return {
    closePreview: (id: string) => {
      const nextPreviews = { ...previewState.previewsById };
      delete nextPreviews[id];
      previewState = {
        activePreviewId:
          previewState.activePreviewId === id
            ? null
            : previewState.activePreviewId,
        previewIds: previewState.previewIds.filter((preview) => preview !== id),
        previewsById: nextPreviews,
      };
    },
    controls: controlsFacade,
    getLocalUploadListState,
    getPreviewState: () => previewState,
    getRetainedRetryFile: (viewerDocumentId = previewId) =>
      localUploadDraftStore.localUploadDraftsRef.current[viewerDocumentId]
        ?.file,
    projectDocumentIds: (projectId = "project-1") =>
      projectDocumentIds(queryClient, "http://api.test", projectId),
    projectDocumentsInvalidated,
    queryClient,
    seedProjectDocuments,
  };
}
