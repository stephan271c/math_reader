export type ViewerDocumentStatus = "loading" | "loaded" | "error";

interface ViewerDocumentSessionBase {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export interface ProjectViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "project";
  backendDocumentId: string;
}

export interface LocalViewerDocumentSession extends ViewerDocumentSessionBase {
  source: "local-upload";
}

export type ViewerDocumentSession =
  | ProjectViewerDocumentSession
  | LocalViewerDocumentSession;

export type PersistableViewerDocumentSession = ProjectViewerDocumentSession;

type ReadonlyViewerDocumentSession<T extends ViewerDocumentSession> =
  T extends ViewerDocumentSession ? Readonly<T> : never;

export type ViewerDocumentSnapshot =
  ReadonlyViewerDocumentSession<ViewerDocumentSession>;

export interface ViewerDocumentLoadSnapshot {
  id: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export type ViewerStateSnapshot = Readonly<{
  openDocumentIds: readonly string[];
  activeDocumentId: string | null;
  documents: Readonly<Record<string, ViewerDocumentSnapshot>>;
}>;

export type ViewerState = ViewerStateSnapshot;

export function createViewerState(): ViewerState {
  return {
    openDocumentIds: [],
    activeDocumentId: null,
    documents: {},
  };
}

function withLoadSnapshot(
  document: ViewerDocumentSnapshot,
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
  document: ViewerDocumentSnapshot,
): ViewerState {
  return {
    ...state,
    documents: {
      ...state.documents,
      [document.id]: document,
    },
  };
}

export function applyViewerDocumentOrder(
  state: ViewerState,
  openDocumentIds: readonly string[],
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
  };
}

interface LocalUploadViewerDocumentSnapshotOptionsBase {
  viewerId: string;
  name?: string;
  status: ViewerDocumentStatus;
  error: string | null;
}

export type LocalUploadViewerDocumentSnapshotOptions =
  LocalUploadViewerDocumentSnapshotOptionsBase;

export function createLocalUploadViewerDocumentSnapshot(
  options: LocalUploadViewerDocumentSnapshotOptions,
): LocalViewerDocumentSession;
export function createLocalUploadViewerDocumentSnapshot(
  options: LocalUploadViewerDocumentSnapshotOptions,
): LocalViewerDocumentSession {
  return {
    id: options.viewerId,
    name: options.name,
    status: options.status,
    error: options.error,
    source: "local-upload" as const,
  };
}

export function createViewerDocumentFromLoadSnapshot(
  document: ViewerDocumentLoadSnapshot,
  existingDocument: ViewerDocumentSnapshot | null | undefined,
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

export interface ViewerDocumentBackendLookup {
  localUploadBackendDocumentIds?: Record<string, string | undefined>;
}

export function backendDocumentIdForViewerDocument(
  document: ViewerDocumentSnapshot | null | undefined,
  lookup: ViewerDocumentBackendLookup = {},
): string | null {
  if (!document) return null;
  if (document.source === "project") return document.backendDocumentId;
  return lookup.localUploadBackendDocumentIds?.[document.id] ?? null;
}

export function backendDocumentIdForViewerId(
  state: Pick<ViewerState, "documents">,
  viewerId: string,
  lookup: ViewerDocumentBackendLookup = {},
): string | null {
  return backendDocumentIdForViewerDocument(state.documents[viewerId], lookup);
}

export function isPersistableViewerDocument(
  document: ViewerDocumentSnapshot | null | undefined,
  lookup: ViewerDocumentBackendLookup = {},
): boolean {
  return backendDocumentIdForViewerDocument(document, lookup) !== null;
}

export function viewerDocumentIdsForBackendId(
  state: Pick<ViewerState, "documents">,
  backendDocumentId: string,
  lookup: ViewerDocumentBackendLookup = {},
): string[] {
  const matches: string[] = [];
  for (const [viewerId, document] of Object.entries(state.documents)) {
    if (
      backendDocumentIdForViewerDocument(document, lookup) === backendDocumentId
    ) {
      matches.push(viewerId);
    }
  }
  return matches;
}

export function openViewerDocumentIdsForBackendId(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
  lookup: ViewerDocumentBackendLookup = {},
): string[] {
  return state.openDocumentIds.filter(
    (viewerId) =>
      backendDocumentIdForViewerId(state, viewerId, lookup) ===
      backendDocumentId,
  );
}

export function openViewerDocumentIdForBackendId(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
  lookup: ViewerDocumentBackendLookup = {},
): string | null {
  return (
    openViewerDocumentIdsForBackendId(state, backendDocumentId, lookup)[0] ??
    null
  );
}

export function isBackendDocumentOpen(
  state: Pick<ViewerState, "documents" | "openDocumentIds">,
  backendDocumentId: string,
  lookup: ViewerDocumentBackendLookup = {},
): boolean {
  return (
    openViewerDocumentIdForBackendId(state, backendDocumentId, lookup) !== null
  );
}

export function viewerDocumentMatchesBackendDocumentId(
  state: Pick<ViewerState, "documents">,
  viewerDocumentId: string,
  backendDocumentId: string,
  lookup: ViewerDocumentBackendLookup = {},
): boolean {
  return (
    backendDocumentIdForViewerId(state, viewerDocumentId, lookup) ===
    backendDocumentId
  );
}
