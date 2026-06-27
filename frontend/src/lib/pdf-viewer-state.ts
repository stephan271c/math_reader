export type ViewerDocumentStatus = "loading" | "loaded" | "error";

export type ViewerDocumentUploadState =
  | { status: "idle" }
  | { status: "uploading"; attemptId: string }
  | { status: "synced"; backendDocumentId: string }
  | { status: "error"; message?: string };

export type ViewerDocumentAnnotationPendingWork = "dirty" | "queued";

export type ViewerDocumentAnnotationSaveState =
  | { status: "idle"; revision?: number }
  | { status: "dirty"; revision?: number }
  | { status: "queued"; revision?: number }
  | {
      status: "saving";
      operationId: string;
      revision?: number;
      pending?: ViewerDocumentAnnotationPendingWork;
    }
  | { status: "saved"; revision: number }
  | { status: "error"; revision?: number }
  | { status: "deferred-by-upload"; revision?: number; operationId?: string };

export type ViewerDocumentIdleAnnotationSaveState = Extract<
  ViewerDocumentAnnotationSaveState,
  { status: "idle" }
>;

type ViewerDocumentUploadDeferredAnnotationSaveState = Extract<
  ViewerDocumentAnnotationSaveState,
  { status: "idle" | "deferred-by-upload" }
>;

interface ViewerDocumentSessionBase {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
  annotationSave: ViewerDocumentAnnotationSaveState;
}

export interface ProjectViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "project";
  backendDocumentId: string;
  upload: { status: "idle" };
}

export interface UploadingLocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
  upload: { status: "uploading"; attemptId: string };
  annotationSave: ViewerDocumentUploadDeferredAnnotationSaveState;
}

export interface FailedLocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
  upload: { status: "error"; message?: string };
  annotationSave: ViewerDocumentUploadDeferredAnnotationSaveState;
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

function idleAnnotationSave(
  revision?: number,
): ViewerDocumentIdleAnnotationSaveState {
  return revision === undefined
    ? { status: "idle" }
    : { status: "idle", revision };
}

function revisionForAnnotationSave(
  annotationSave: ViewerDocumentAnnotationSaveState | undefined,
): number | undefined {
  return annotationSave && "revision" in annotationSave
    ? annotationSave.revision
    : undefined;
}

function annotationSaveForUploadTransition(
  current: ViewerDocumentSession,
  upload:
    | UploadingLocalViewerDocumentSession["upload"]
    | FailedLocalViewerDocumentSession["upload"],
): ViewerDocumentUploadDeferredAnnotationSaveState;
function annotationSaveForUploadTransition(
  current: ViewerDocumentSession,
  upload: SyncedLocalViewerDocumentSession["upload"],
): ViewerDocumentAnnotationSaveState;
function annotationSaveForUploadTransition(
  current: ViewerDocumentSession,
  upload: ViewerDocumentUploadState,
): ViewerDocumentAnnotationSaveState {
  if (upload.status !== "synced") {
    const revision = revisionForAnnotationSave(current.annotationSave);
    if (
      current.annotationSave.status === "dirty" ||
      current.annotationSave.status === "queued" ||
      current.annotationSave.status === "saving" ||
      current.annotationSave.status === "deferred-by-upload"
    ) {
      return deferredAnnotationSave(current.annotationSave);
    }
    return idleAnnotationSave();
  }
  if (current.annotationSave.status === "deferred-by-upload") {
    const revision = revisionForAnnotationSave(current.annotationSave);
    return revision === undefined
      ? { status: "queued" }
      : { status: "queued", revision };
  }
  return current.annotationSave;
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
  annotationSave?: ViewerDocumentAnnotationSaveState;
}): ProjectViewerDocumentSession {
  return {
    id: options.id,
    name: options.name,
    status: options.status,
    error: options.error,
    source: "project",
    backendDocumentId: options.id,
    upload: { status: "idle" },
    annotationSave: options.annotationSave ?? idleAnnotationSave(),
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
    annotationSave?: ViewerDocumentUploadDeferredAnnotationSaveState;
  };

export type FailedLocalViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase & {
    upload: FailedLocalViewerDocumentSession["upload"];
    annotationSave?: ViewerDocumentUploadDeferredAnnotationSaveState;
  };

export type SyncedLocalViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase & {
    upload: SyncedLocalViewerDocumentSession["upload"];
    annotationSave?: ViewerDocumentAnnotationSaveState;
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
      annotationSave: options.annotationSave ?? idleAnnotationSave(),
    };
  }
  if (isFailedLocalViewerDocumentSnapshotOptions(options)) {
    return {
      ...base,
      upload: options.upload,
      annotationSave: options.annotationSave ?? idleAnnotationSave(),
    };
  }
  return {
    ...base,
    upload: options.upload,
    annotationSave: options.annotationSave ?? idleAnnotationSave(),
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

function requireLocalUploadDocument(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  transitionName: string,
): LocalViewerDocumentSession {
  const current = state.documents[viewerDocumentId];
  if (!current) {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires an existing local upload session.`,
    );
  }
  if (current.source !== "local-upload") {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires a local upload session.`,
    );
  }
  return current;
}

function requirePersistableDocument(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  transitionName: string,
): PersistableViewerDocumentSession {
  const current = state.documents[viewerDocumentId];
  if (!current) {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires an existing persistable document.`,
    );
  }
  if (!isPersistableViewerDocument(current)) {
    throw new Error(
      `Viewer state invariant violated: ${transitionName} for document "${viewerDocumentId}" requires a persistable document.`,
    );
  }
  return current;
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
      annotationSave: current
        ? annotationSaveForUploadTransition(current, upload)
        : idleAnnotationSave(),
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
      annotationSave: annotationSaveForUploadTransition(current, upload),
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
      annotationSave: annotationSaveForUploadTransition(current, upload),
    }),
  );
}

function updateStrictAnnotationSave(
  state: ViewerState,
  viewerDocumentId: string,
  transitionName: string,
  nextAnnotationSave: (
    current: PersistableViewerDocumentSession,
  ) => ViewerDocumentAnnotationSaveState,
): ViewerState {
  const current = requirePersistableDocument(
    state,
    viewerDocumentId,
    transitionName,
  );
  return upsertViewerDocument(state, {
    ...current,
    annotationSave: nextAnnotationSave(current),
  });
}

function updateExistingAnnotationSave(
  state: ViewerState,
  viewerDocumentId: string,
  nextAnnotationSave: (
    current: PersistableViewerDocumentSession,
  ) => ViewerDocumentAnnotationSaveState,
): ViewerState {
  const current = state.documents[viewerDocumentId];
  if (!current) return state;
  if (!isPersistableViewerDocument(current)) {
    return upsertViewerDocument(state, {
      ...current,
      annotationSave: deferredAnnotationSave(current.annotationSave),
    });
  }
  return upsertViewerDocument(state, {
    ...current,
    annotationSave: nextAnnotationSave(current),
  });
}

function deferredAnnotationSave(
  current: ViewerDocumentAnnotationSaveState,
): ViewerDocumentUploadDeferredAnnotationSaveState {
  const revision = revisionForAnnotationSave(current);
  const operationId =
    current.status === "saving" ? current.operationId : undefined;
  return {
    status: "deferred-by-upload",
    ...(revision === undefined ? {} : { revision }),
    ...(operationId === undefined ? {} : { operationId }),
  };
}

function dirtyAnnotationSave(
  current: ViewerDocumentAnnotationSaveState,
): ViewerDocumentAnnotationSaveState {
  const revision = revisionForAnnotationSave(current);
  if (current.status === "saving") {
    return current.pending === "queued"
      ? current
      : { ...current, pending: "dirty" };
  }
  return revision === undefined
    ? { status: "dirty" }
    : { status: "dirty", revision };
}

function queuedAnnotationSave(
  current: ViewerDocumentAnnotationSaveState,
): ViewerDocumentAnnotationSaveState {
  const revision = revisionForAnnotationSave(current);
  if (current.status === "saving") {
    return { ...current, pending: "queued" };
  }
  return revision === undefined
    ? { status: "queued" }
    : { status: "queued", revision };
}

function pendingAnnotationSaveAfterCompletion(
  current: ViewerDocumentAnnotationSaveState,
  revision?: number,
): ViewerDocumentAnnotationSaveState | null {
  const nextRevision = revision ?? revisionForAnnotationSave(current);
  const pendingStatus =
    current.status === "saving" ? current.pending : current.status;
  if (pendingStatus === "dirty") {
    return nextRevision === undefined
      ? { status: "dirty" }
      : { status: "dirty", revision: nextRevision };
  }
  if (pendingStatus === "queued") {
    return nextRevision === undefined
      ? { status: "queued" }
      : { status: "queued", revision: nextRevision };
  }
  return null;
}

export function applyAnnotationChanged(
  state: ViewerState,
  viewerDocumentId: string,
): ViewerState {
  return updateExistingAnnotationSave(state, viewerDocumentId, (current) =>
    dirtyAnnotationSave(current.annotationSave),
  );
}

export function applyAnnotationSaveQueued(
  state: ViewerState,
  viewerDocumentId: string,
): ViewerState {
  return updateExistingAnnotationSave(state, viewerDocumentId, (current) =>
    queuedAnnotationSave(current.annotationSave),
  );
}

export function applyAnnotationSaveStarted(
  state: ViewerState,
  viewerDocumentId: string,
  operationId = `${viewerDocumentId}:annotation-save`,
): ViewerState {
  return updateStrictAnnotationSave(
    state,
    viewerDocumentId,
    "annotation save start",
    (current) =>
      current.annotationSave.status === "saving"
        ? current.annotationSave
        : {
            status: "saving",
            operationId,
            revision: revisionForAnnotationSave(current.annotationSave),
          },
  );
}

export function applyAnnotationSaveSucceeded(
  state: ViewerState,
  viewerDocumentId: string,
  revision: number,
): ViewerState {
  return updateStrictAnnotationSave(
    state,
    viewerDocumentId,
    "annotation save success",
    (current) =>
      pendingAnnotationSaveAfterCompletion(
        current.annotationSave,
        revision,
      ) ?? {
        status: "saved",
        revision,
      },
  );
}

export function applyAnnotationSaveFailed(
  state: ViewerState,
  viewerDocumentId: string,
): ViewerState {
  return updateStrictAnnotationSave(
    state,
    viewerDocumentId,
    "annotation save failure",
    (current) =>
      pendingAnnotationSaveAfterCompletion(current.annotationSave) ?? {
        status: "error",
        revision: revisionForAnnotationSave(current.annotationSave),
      },
  );
}

export function applyAnnotationSaveStartFailed(
  state: ViewerState,
  viewerDocumentId: string,
): ViewerState {
  return updateStrictAnnotationSave(
    state,
    viewerDocumentId,
    "annotation save start failure",
    (current) => ({
      status: "error",
      revision: revisionForAnnotationSave(current.annotationSave),
    }),
  );
}

export function applyAnnotationSaveDeferredByUpload(
  state: ViewerState,
  viewerDocumentId: string,
): ViewerState {
  return updateExistingAnnotationSave(state, viewerDocumentId, (current) =>
    deferredAnnotationSave(current.annotationSave),
  );
}

export function hasPendingAnnotationSave(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
): boolean {
  const status = state.documents[viewerDocumentId]?.annotationSave.status;
  return (
    status === "dirty" ||
    status === "queued" ||
    status === "saving" ||
    status === "deferred-by-upload"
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
