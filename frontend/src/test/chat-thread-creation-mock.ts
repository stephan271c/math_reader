import type { ChatThreadCreate } from "@/lib/api-client/types.gen";

export function chatThreadCreationOperationKey(
  projectId: string,
  idempotencyKey: string,
): string {
  return `${projectId}\u0000${idempotencyKey}`;
}

export function normalizedChatThreadCreateFingerprint(
  payload: ChatThreadCreate,
): string {
  const workspaceState = payload.workspaceState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
  };
  return JSON.stringify({
    title: payload.title.trim().split(/\s+/).join(" "),
    workspaceState: {
      activeDocumentId: workspaceState.activeDocumentId,
      openDocumentIds: workspaceState.openDocumentIds,
      pageByDocumentId: Object.fromEntries(
        Object.entries(workspaceState.pageByDocumentId).sort(
          ([left], [right]) => left.localeCompare(right),
        ),
      ),
    },
  });
}
