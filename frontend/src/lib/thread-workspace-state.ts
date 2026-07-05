import type { QueryClient } from "@tanstack/react-query";

import type {
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";
import type { DocumentRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { isValidWorkspacePageNumber } from "@/lib/workspace-state-transitions";
import type { PersistedProjectWorkspaceState } from "@/lib/workspace-state-types";

export type ThreadWorkspacePayload = ChatThreadWorkspaceStateUpdate;
export type ThreadWorkspaceReadState = ChatThreadWorkspaceStateRead;
export type FirstThreadWorkspaceHandoff = {
  scope: {
    apiUrl: string;
    projectId: string;
    threadId: null;
  };
  payload: ThreadWorkspacePayload | null;
};

type ThreadWorkspaceShape = Pick<
  ChatThreadWorkspaceStateRead,
  "activeDocumentId" | "openDocumentIds" | "pageByDocumentId"
>;

export type FirstThreadWorkspaceSnapshotApplication = {
  apply: () => Promise<void>;
  seededWorkspaceState: ThreadWorkspaceReadState | null;
  thread: ChatThread;
};

type PersistFirstThreadWorkspaceState = (
  payload: ThreadWorkspacePayload,
) => Promise<ThreadWorkspaceReadState>;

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

export function createFirstThreadWorkspaceHandoff({
  payload,
  scope,
}: FirstThreadWorkspaceHandoff): FirstThreadWorkspaceHandoff {
  return {
    scope,
    payload: payload ? cloneThreadWorkspacePayload(payload) : null,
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

function patchInitialWorkspaceCache({
  apiUrl,
  expectedWorkspaceState,
  nextWorkspaceState,
  queryClient,
  thread,
}: {
  apiUrl: string;
  expectedWorkspaceState: ThreadWorkspaceReadState;
  nextWorkspaceState: ThreadWorkspaceReadState;
  queryClient: QueryClient;
  thread: ChatThread;
}): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    (currentThread) => {
      if (!currentThread) {
        return { ...thread, workspaceState: nextWorkspaceState };
      }
      if (
        !sameThreadWorkspaceState(
          currentThread.workspaceState,
          expectedWorkspaceState,
        )
      ) {
        return currentThread;
      }
      return { ...currentThread, workspaceState: nextWorkspaceState };
    },
  );
}

export function createFirstThreadWorkspaceSnapshotApplication({
  apiUrl,
  handoff,
  persistWorkspaceState,
  projectId,
  queryClient,
  thread,
}: {
  apiUrl: string;
  handoff: FirstThreadWorkspaceHandoff | null;
  persistWorkspaceState: PersistFirstThreadWorkspaceState;
  projectId: string;
  queryClient: QueryClient;
  thread: ChatThread;
}): FirstThreadWorkspaceSnapshotApplication {
  const snapshotWorkspacePayload =
    handoff?.scope.apiUrl === apiUrl &&
    handoff.scope.projectId === projectId &&
    handoff.scope.threadId === null &&
    handoff.payload
      ? cloneThreadWorkspacePayload(handoff.payload)
      : null;

  if (!snapshotWorkspacePayload) {
    return {
      apply: async () => undefined,
      seededWorkspaceState: null,
      thread,
    };
  }

  const seededWorkspaceState = threadWorkspaceStateWithSchemaVersion(
    snapshotWorkspacePayload,
  );
  const threadWithSeededWorkspaceState = {
    ...thread,
    workspaceState: seededWorkspaceState,
  };

  return {
    apply: async () => {
      const persistedWorkspaceState = await persistWorkspaceState(
        cloneThreadWorkspacePayload(snapshotWorkspacePayload),
      );
      patchInitialWorkspaceCache({
        apiUrl,
        expectedWorkspaceState: seededWorkspaceState,
        nextWorkspaceState: persistedWorkspaceState,
        queryClient,
        thread,
      });
    },
    seededWorkspaceState,
    thread: threadWithSeededWorkspaceState,
  };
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
