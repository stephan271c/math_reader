import { requireLocalUploadDocument } from "@/lib/pdf-viewer-state-invariants";

export type ViewerDocumentStatus = "loading" | "loaded" | "error";

export type ViewerDocumentUploadState =
  | { status: "idle" }
  | { status: "uploading"; attemptId: string }
  | { status: "synced"; backendDocumentId: string }
  | { status: "error"; message?: string };

interface ViewerDocumentSessionBase {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export interface ProjectViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "project";
  backendDocumentId: string;
  upload: { status: "idle" };
}

export interface UploadingLocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
  upload: { status: "uploading"; attemptId: string };
}

export interface FailedLocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
  upload: { status: "error"; message?: string };
}

export interface SyncedLocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
  upload: { status: "synced"; backendDocumentId: string };
}

export type ViewerDocumentSession =
  | ProjectViewerDocumentSession
  | UploadingLocalViewerDocumentSession
  | FailedLocalViewerDocumentSession
  | SyncedLocalViewerDocumentSession;

export type LocalViewerDocumentSession =
  | UploadingLocalViewerDocumentSession
  | FailedLocalViewerDocumentSession
  | SyncedLocalViewerDocumentSession;

export type PersistableViewerDocumentSession =
  | ProjectViewerDocumentSession
  | SyncedLocalViewerDocumentSession;

export type ViewerDocumentSnapshot = ViewerDocumentSession;

export interface ViewerDocumentLoadSnapshot {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export interface ViewerState {
  openDocumentIds: string[];
  activeDocumentId: string | null;
  documents: Record<string, ViewerDocumentSession>;
}

export function createViewerState(): ViewerState {
  return {
    openDocumentIds: [],
    activeDocumentId: null,
    documents: {},
  };
}

function withLoadSnapshot(
  document: ViewerDocumentSession,
  load: ViewerDocumentLoadSnapshot,
): ViewerDocumentSession {
  return {
    ...document,
    name: load.name ?? document.name,
    status: load.status,
    error: load.error,
  };
}

export function upsertViewerDocument(
  state: ViewerState,
  document: ViewerDocumentSession,
): ViewerState {
  return {
    ...state,
    documents: {
      ...state.documents,
      [document.id]: document,
    },
  };
}

export function createProjectViewerDocumentSnapshot(options: {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}): ProjectViewerDocumentSession {
  return {
    id: options.id,
    name: options.name,
    status: options.status,
    error: options.error,
    source: "project",
    backendDocumentId: options.id,
    upload: { status: "idle" },
  };
}

interface LocalUploadViewerDocumentSnapshotOptionsBase {
  viewerId: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export type UploadingLocalViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase & {
    upload: UploadingLocalViewerDocumentSession["upload"];
  };

export type FailedLocalViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase & {
    upload: FailedLocalViewerDocumentSession["upload"];
  };

export type SyncedLocalViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase & {
    upload: SyncedLocalViewerDocumentSession["upload"];
  };

export type LocalUploadViewerDocumentSnapshotOptions =
  | UploadingLocalViewerDocumentSnapshotOptions
  | FailedLocalViewerDocumentSnapshotOptions
  | SyncedLocalViewerDocumentSnapshotOptions;

function isUploadingLocalViewerDocumentSnapshotOptions(
  options: LocalUploadViewerDocumentSnapshotOptions,
): options is UploadingLocalViewerDocumentSnapshotOptions {
  return options.upload.status === "uploading";
}

function isFailedLocalViewerDocumentSnapshotOptions(
  options: LocalUploadViewerDocumentSnapshotOptions,
): options is FailedLocalViewerDocumentSnapshotOptions {
  return options.upload.status === "error";
}

export function createLocalUploadViewerDocumentSnapshot(
  options: UploadingLocalViewerDocumentSnapshotOptions,
): UploadingLocalViewerDocumentSession;
export function createLocalUploadViewerDocumentSnapshot(
  options: FailedLocalViewerDocumentSnapshotOptions,
): FailedLocalViewerDocumentSession;
export function createLocalUploadViewerDocumentSnapshot(
  options: SyncedLocalViewerDocumentSnapshotOptions,
): SyncedLocalViewerDocumentSession;
export function createLocalUploadViewerDocumentSnapshot(
  options: LocalUploadViewerDocumentSnapshotOptions,
):
  | UploadingLocalViewerDocumentSession
  | FailedLocalViewerDocumentSession
  | SyncedLocalViewerDocumentSession;
export function createLocalUploadViewerDocumentSnapshot(
  options: LocalUploadViewerDocumentSnapshotOptions,
):
  | UploadingLocalViewerDocumentSession
  | FailedLocalViewerDocumentSession
  | SyncedLocalViewerDocumentSession {
  const base = {
    id: options.viewerId,
    name: options.name,
    status: options.status,
    error: options.error,
    source: "local-upload" as const,
  };
  if (isUploadingLocalViewerDocumentSnapshotOptions(options)) {
    return {
      ...base,
      upload: options.upload,
    };
  }
  if (isFailedLocalViewerDocumentSnapshotOptions(options)) {
    return {
      ...base,
      upload: options.upload,
    };
  }
  return {
    ...base,
    upload: options.upload,
  };
}

export function createViewerDocumentFromLoadSnapshot(
  document: ViewerDocumentLoadSnapshot,
  existingDocument: ViewerDocumentSession | null | undefined,
): ViewerDocumentSession {
  if (existingDocument) {
    return withLoadSnapshot(existingDocument, document);
  }
  return createProjectViewerDocumentSnapshot(document);
}

export function activeViewerDocumentSnapshot(
  state: Pick<ViewerState, "activeDocumentId" | "documents">,
): ViewerDocumentSnapshot | null {
  if (state.activeDocumentId === null) {
    return null;
  }

  const document = state.documents[state.activeDocumentId];
  if (!document) {
    throw new Error(
      `Viewer state invariant violated: active document "${state.activeDocumentId}" has no document snapshot.`,
    );
  }
  return document;
}

export function backendDocumentIdForViewerDocument(
  document: ViewerDocumentSession | null | undefined,
): string | null {
  if (!document) return null;
  if (document.source === "project") return document.backendDocumentId;
  if (document.upload.status === "synced")
    return document.upload.backendDocumentId;
  return null;
}

export function backendDocumentIdForViewerId(
  state: Pick<ViewerState, "documents">,
  viewerId: string,
): string | null {
  return backendDocumentIdForViewerDocument(state.documents[viewerId]);
}

export function projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
  state: Pick<ViewerState, "documents">,
  viewerId: string,
): string {
  return backendDocumentIdForViewerId(state, viewerId) ?? viewerId;
}

export function isPersistableViewerDocument(
  document: ViewerDocumentSession | null | undefined,
): document is PersistableViewerDocumentSession {
  return backendDocumentIdForViewerDocument(document) !== null;
}

export function localUploadCanRetry(
  document: ViewerDocumentSession | null | undefined,
): boolean {
  return (
    document?.source === "local-upload" && document.upload.status === "error"
  );
}

export function viewerDocumentIdsForBackendId(
  state: Pick<ViewerState, "documents">,
  backendDocumentId: string,
): string[] {
  const matches: string[] = [];
  for (const [viewerId, document] of Object.entries(state.documents)) {
    if (backendDocumentIdForViewerDocument(document) === backendDocumentId) {
      matches.push(viewerId);
    }
  }
  return matches;
}

export function openViewerDocumentIdsForBackendId(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
): string[] {
  return state.openDocumentIds.filter(
    (viewerId) =>
      backendDocumentIdForViewerId(state, viewerId) === backendDocumentId,
  );
}

export function openViewerDocumentIdForBackendId(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
): string | null {
  return openViewerDocumentIdsForBackendId(state, backendDocumentId)[0] ?? null;
}

export function isBackendDocumentOpen(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
): boolean {
  return openViewerDocumentIdForBackendId(state, backendDocumentId) !== null;
}

export function viewerDocumentMatchesBackendDocumentId(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  backendDocumentId: string,
): boolean {
  return (
    backendDocumentIdForViewerId(state, viewerDocumentId) === backendDocumentId
  );
}

function applyLocalUploadStartedTransition(
  state: ViewerState,
  viewerDocumentId: string,
  fallbackName: string | undefined,
  uploadAttemptId: string,
): ViewerState {
  const current = state.documents[viewerDocumentId];
  const upload: UploadingLocalViewerDocumentSession["upload"] = {
    status: "uploading",
    attemptId: uploadAttemptId,
  };
  return upsertViewerDocument(
    state,
    createLocalUploadViewerDocumentSnapshot({
      viewerId: viewerDocumentId,
      name: current?.name ?? fallbackName,
      status: current?.status ?? "loaded",
      error: null,
      upload,
    }),
  );
}

export function applyLocalUploadStarted(
  state: ViewerState,
  viewerDocumentId: string,
  fallbackName: string | undefined,
  uploadAttemptId: string,
): ViewerState {
  return applyLocalUploadStartedTransition(
    state,
    viewerDocumentId,
    fallbackName,
    uploadAttemptId,
  );
}

export function applyLocalUploadSynced(
  state: ViewerState,
  viewerDocumentId: string,
  backendDocumentId: string,
  fallbackName?: string,
): ViewerState {
  const current = requireLocalUploadDocument(
    state,
    viewerDocumentId,
    "local upload sync",
  );
  const upload = { status: "synced" as const, backendDocumentId };
  return upsertViewerDocument(
    state,
    createLocalUploadViewerDocumentSnapshot({
      viewerId: viewerDocumentId,
      name: current.name ?? fallbackName,
      status: current.status,
      error: null,
      upload,
    }),
  );
}

export function applyLocalUploadFailed(
  state: ViewerState,
  viewerDocumentId: string,
  message?: string,
  fallbackName?: string,
): ViewerState {
  const current = requireLocalUploadDocument(
    state,
    viewerDocumentId,
    "local upload failure",
  );
  const upload = { status: "error" as const, message };
  return upsertViewerDocument(
    state,
    createLocalUploadViewerDocumentSnapshot({
      viewerId: viewerDocumentId,
      name: current.name ?? fallbackName,
      status: current.status,
      error: current.error,
      upload,
    }),
  );
}

export function applyLocalUploadOpenFailed(
  state: ViewerState,
  viewerDocumentId: string,
  message: string,
  fallbackName?: string,
): ViewerState {
  const current = state.documents[viewerDocumentId]
    ? requireLocalUploadDocument(
        state,
        viewerDocumentId,
        "local upload open failure",
      )
    : null;
  const upload = { status: "error" as const, message };
  return upsertViewerDocument(
    state,
    createLocalUploadViewerDocumentSnapshot({
      viewerId: viewerDocumentId,
      name: current?.name ?? fallbackName,
      status: "error",
      error: message,
      upload,
    }),
  );
}

export function applyViewerDocumentOrder(
  state: ViewerState,
  openDocumentIds: string[],
): ViewerState {
  return {
    ...state,
    openDocumentIds: [...new Set(openDocumentIds)],
  };
}

export function applyViewerActiveDocument(
  state: ViewerState,
  activeDocumentId: string | null,
): ViewerState {
  return {
    ...state,
    activeDocumentId,
  };
}

export function applyViewerClosedDocument(
  state: ViewerState,
  documentId: string,
): ViewerState {
  const nextDocuments = { ...state.documents };
  delete nextDocuments[documentId];

  const nextOpenIds = state.openDocumentIds.filter((id) => id !== documentId);
  return {
    openDocumentIds: nextOpenIds,
    activeDocumentId:
      state.activeDocumentId === documentId ? null : state.activeDocumentId,
    documents: nextDocuments,
  };
}
