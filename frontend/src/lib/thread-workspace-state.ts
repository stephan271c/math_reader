import type {
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";
import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { isValidWorkspacePageNumber } from "@/lib/workspace-state-transitions";
import type { PersistedProjectWorkspaceState } from "@/lib/workspace-state-types";

export type ThreadWorkspacePayload = ChatThreadWorkspaceStateUpdate;
export type ThreadWorkspaceReadState = ChatThreadWorkspaceStateRead;

type ThreadWorkspaceShape = Pick<
  ChatThreadWorkspaceStateRead,
  "activeDocumentId" | "openDocumentIds" | "pageByDocumentId"
>;

type ThreadWorkspacePersistenceScope = {
  apiUrl: string;
  threadId: string;
};

const pendingPersistenceThreadWorkspaceSignatures = new Map<
  string,
  Set<string>
>();

export const EMPTY_THREAD_WORKSPACE_STATE: ThreadWorkspaceReadState = {
  activeDocumentId: null,
  openDocumentIds: [],
  pageByDocumentId: {},
  schemaVersion: 1,
};

export interface ViewerThreadWorkspacePayloadOptions {
  currentPageByDocument: Record<string, number>;
  projectDocuments: Pick<DocumentRead, "id">[];
  viewerIdentity: {
    backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  };
  viewerState: Pick<ViewerState, "activeDocumentId" | "openDocumentIds">;
}

function appendUniqueValidDocumentId(
  ids: string[],
  documentId: string,
  validDocumentIds: ReadonlySet<string>,
) {
  if (!validDocumentIds.has(documentId) || ids.includes(documentId)) {
    return;
  }
  ids.push(documentId);
}

export function cloneThreadWorkspacePayload(
  payload: ChatThreadWorkspaceStateUpdate,
): ChatThreadWorkspaceStateUpdate {
  return {
    activeDocumentId: payload.activeDocumentId,
    openDocumentIds: [...payload.openDocumentIds],
    pageByDocumentId: { ...payload.pageByDocumentId },
  };
}

export function threadWorkspaceStateWithSchemaVersion(
  state: ChatThreadWorkspaceStateUpdate,
): ChatThreadWorkspaceStateRead {
  return {
    ...cloneThreadWorkspacePayload(state),
    schemaVersion: 1,
  };
}

export function markThreadWorkspaceStateAsPendingPersistence<
  T extends ThreadWorkspaceReadState,
>({
  apiUrl,
  state,
  threadId,
}: ThreadWorkspacePersistenceScope & { state: T }): T {
  const scopeKey = threadWorkspacePersistenceScopeKey({ apiUrl, threadId });
  const signatures =
    pendingPersistenceThreadWorkspaceSignatures.get(scopeKey) ?? new Set();
  signatures.add(threadWorkspacePayloadSignature(state));
  pendingPersistenceThreadWorkspaceSignatures.set(scopeKey, signatures);
  return state;
}

export function clearThreadWorkspaceStatePendingPersistence({
  apiUrl,
  threadId,
}: ThreadWorkspacePersistenceScope & { state?: ThreadWorkspaceShape }): void {
  pendingPersistenceThreadWorkspaceSignatures.delete(
    threadWorkspacePersistenceScopeKey({ apiUrl, threadId }),
  );
}

export function isThreadWorkspaceStatePendingPersistence(
  input: ThreadWorkspacePersistenceScope & {
    state: ThreadWorkspaceShape | null | undefined;
  },
): boolean {
  if (!input.state) {
    return false;
  }
  return (
    pendingPersistenceThreadWorkspaceSignatures
      .get(threadWorkspacePersistenceScopeKey(input))
      ?.has(threadWorkspacePayloadSignature(input.state)) ?? false
  );
}

export function threadWorkspaceUpdateFromRead(
  state: ChatThreadWorkspaceStateRead,
): ChatThreadWorkspaceStateUpdate {
  return cloneThreadWorkspacePayload(state);
}

export function threadWorkspacePayloadSignature(
  payload: ThreadWorkspaceShape,
): string {
  return JSON.stringify({
    activeDocumentId: payload.activeDocumentId,
    openDocumentIds: payload.openDocumentIds,
    pageByDocumentId: Object.fromEntries(
      Object.entries(payload.pageByDocumentId).sort(([left], [right]) =>
        left.localeCompare(right),
      ),
    ),
  });
}

export function sameThreadWorkspaceState(
  left: ThreadWorkspaceShape,
  right: ThreadWorkspaceShape,
): boolean {
  return (
    threadWorkspacePayloadSignature(left) ===
    threadWorkspacePayloadSignature(right)
  );
}

function threadWorkspacePersistenceScopeKey({
  apiUrl,
  threadId,
}: ThreadWorkspacePersistenceScope): string {
  return `${apiUrl}\u0000${threadId}`;
}

export function createThreadWorkspacePayloadFromViewerState({
  currentPageByDocument,
  projectDocuments,
  viewerIdentity,
  viewerState,
}: ViewerThreadWorkspacePayloadOptions): ChatThreadWorkspaceStateUpdate {
  const validDocumentIds = new Set(
    projectDocuments.map((document) => document.id),
  );
  const openDocumentIds: string[] = [];

  for (const viewerDocumentId of viewerState.openDocumentIds) {
    const documentId =
      viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
    if (!documentId) continue;
    appendUniqueValidDocumentId(openDocumentIds, documentId, validDocumentIds);
  }

  const openDocumentIdSet = new Set(openDocumentIds);
  const resolvedActiveDocumentId = viewerState.activeDocumentId
    ? viewerIdentity.backendDocumentIdForViewerId(viewerState.activeDocumentId)
    : null;
  const activeDocumentId =
    resolvedActiveDocumentId && openDocumentIdSet.has(resolvedActiveDocumentId)
      ? resolvedActiveDocumentId
      : (openDocumentIds[0] ?? null);
  const pageByDocumentId: Record<string, number> = {};

  for (const [viewerDocumentId, pageNumber] of Object.entries(
    currentPageByDocument,
  )) {
    const documentId =
      viewerIdentity.backendDocumentIdForViewerId(viewerDocumentId);
    if (
      documentId &&
      openDocumentIdSet.has(documentId) &&
      isValidWorkspacePageNumber(pageNumber)
    ) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    openDocumentIds,
    activeDocumentId,
    pageByDocumentId,
  };
}

export function threadWorkspaceReadToProjectWorkspace(
  state: ChatThreadWorkspaceStateRead,
): PersistedProjectWorkspaceState {
  return {
    activeDocumentId: state.activeDocumentId,
    openDocumentIds: [...state.openDocumentIds],
    pageByDocumentId: { ...state.pageByDocumentId },
    updatedAt: "",
  };
}
