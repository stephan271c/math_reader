export type ViewerDocumentStatus = "loading" | "loaded" | "error";

export type ViewerDocumentUploadState =
  | { status: "idle" }
  | { status: "uploading" }
  | { status: "synced"; backendDocumentId: string }
  | { status: "error"; message?: string };

export type ViewerDocumentAnnotationPendingWork = "dirty" | "queued";

export type ViewerDocumentAnnotationSaveState =
  | { status: "idle"; revision?: number }
  | { status: "dirty"; revision?: number }
  | { status: "queued"; revision?: number }
  | {
      status: "saving";
      revision?: number;
      pending?: ViewerDocumentAnnotationPendingWork;
    }
  | { status: "saved"; revision: number }
  | { status: "error"; revision?: number }
  | { status: "deferred-by-upload"; revision?: number };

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
  upload: { status: "uploading" };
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
  current: ViewerDocumentSession | undefined,
  upload:
    | UploadingLocalViewerDocumentSession["upload"]
    | FailedLocalViewerDocumentSession["upload"],
): ViewerDocumentUploadDeferredAnnotationSaveState;
function annotationSaveForUploadTransition(
  current: ViewerDocumentSession | undefined,
  upload: SyncedLocalViewerDocumentSession["upload"],
): ViewerDocumentAnnotationSaveState;
function annotationSaveForUploadTransition(
  current: ViewerDocumentSession | undefined,
  upload: ViewerDocumentUploadState,
): ViewerDocumentAnnotationSaveState {
  if (upload.status !== "synced") {
    const revision = revisionForAnnotationSave(current?.annotationSave);
    if (
      current?.annotationSave.status === "dirty" ||
      current?.annotationSave.status === "queued" ||
      current?.annotationSave.status === "saving" ||
      current?.annotationSave.status === "deferred-by-upload"
    ) {
      return revision === undefined
        ? { status: "deferred-by-upload" }
        : { status: "deferred-by-upload", revision };
    }
    return idleAnnotationSave();
  }
  if (current?.annotationSave.status === "deferred-by-upload") {
    const revision = revisionForAnnotationSave(current.annotationSave);
    return revision === undefined
      ? { status: "queued" }
      : { status: "queued", revision };
  }
  return current?.annotationSave ?? idleAnnotationSave();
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
    annotationSave:
      options.annotationSave ??
      annotationSaveForUploadTransition(undefined, options.upload),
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

export function canAutosaveViewerDocumentAnnotations(
  document: ViewerDocumentSession | null | undefined,
): document is PersistableViewerDocumentSession {
  return isPersistableViewerDocument(document);
}

export function documentCanSendToChatContext(
  document: ViewerDocumentSession | null | undefined,
): boolean {
  return isPersistableViewerDocument(document);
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

export function applyViewerDocumentSnapshot(
  state: ViewerState,
  document: ViewerDocumentSession,
): ViewerState {
  return upsertViewerDocument(state, document);
}

function applyViewerDocumentUpload(
  state: ViewerState,
  viewerDocumentId: string,
  upload: Exclude<ViewerDocumentUploadState, { status: "idle" }>,
  fallbackName?: string,
): ViewerState {
  const current = state.documents[viewerDocumentId];
  const options = {
    viewerId: viewerDocumentId,
    name: current?.name ?? fallbackName,
    status: current?.status ?? "loaded",
    error: upload.status === "error" ? (current?.error ?? null) : null,
  };
  switch (upload.status) {
    case "uploading":
      return upsertViewerDocument(
        state,
        createLocalUploadViewerDocumentSnapshot({
          ...options,
          upload,
          annotationSave: annotationSaveForUploadTransition(current, upload),
        }),
      );
    case "error":
      return upsertViewerDocument(
        state,
        createLocalUploadViewerDocumentSnapshot({
          ...options,
          upload,
          annotationSave: annotationSaveForUploadTransition(current, upload),
        }),
      );
    case "synced":
      return upsertViewerDocument(
        state,
        createLocalUploadViewerDocumentSnapshot({
          ...options,
          upload,
          annotationSave: annotationSaveForUploadTransition(current, upload),
        }),
      );
  }
}

export function applyLocalUploadStarted(
  state: ViewerState,
  viewerDocumentId: string,
  fallbackName?: string,
): ViewerState {
  return applyViewerDocumentUpload(
    state,
    viewerDocumentId,
    { status: "uploading" },
    fallbackName,
  );
}

export function applyLocalUploadSynced(
  state: ViewerState,
  viewerDocumentId: string,
  backendDocumentId: string,
  fallbackName?: string,
): ViewerState {
  return applyViewerDocumentUpload(
    state,
    viewerDocumentId,
    { status: "synced", backendDocumentId },
    fallbackName,
  );
}

export function applyLocalUploadFailed(
  state: ViewerState,
  viewerDocumentId: string,
  message?: string,
  fallbackName?: string,
): ViewerState {
  return applyViewerDocumentUpload(
    state,
    viewerDocumentId,
    { status: "error", message },
    fallbackName,
  );
}

function updateAnnotationSave(
  state: ViewerState,
  viewerDocumentId: string,
  nextAnnotationSave: (
    current: PersistableViewerDocumentSession,
  ) => ViewerDocumentAnnotationSaveState,
): ViewerState {
  const current = state.documents[viewerDocumentId];
  if (!canAutosaveViewerDocumentAnnotations(current)) {
    return state;
  }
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
  if (!canAutosaveViewerDocumentAnnotations(current)) {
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
  return revision === undefined
    ? { status: "deferred-by-upload" }
    : { status: "deferred-by-upload", revision };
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
): ViewerState {
  return updateAnnotationSave(state, viewerDocumentId, (current) =>
    current.annotationSave.status === "saving"
      ? current.annotationSave
      : {
          status: "saving",
          revision: revisionForAnnotationSave(current.annotationSave),
        },
  );
}

export function applyAnnotationSaveSucceeded(
  state: ViewerState,
  viewerDocumentId: string,
  revision: number,
): ViewerState {
  return updateAnnotationSave(
    state,
    viewerDocumentId,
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
  return updateAnnotationSave(
    state,
    viewerDocumentId,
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
  return updateAnnotationSave(state, viewerDocumentId, (current) => ({
    status: "error",
    revision: revisionForAnnotationSave(current.annotationSave),
  }));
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
