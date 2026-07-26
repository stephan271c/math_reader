import type { QueryClient } from "@tanstack/react-query";

import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";

export type ChatAnchorMutationScope =
  | Readonly<{
      documentIds: readonly string[];
      kind: "exact";
    }>
  | Readonly<{ kind: "unknown" }>;

export function upsertChatAnchorInDocument(
  anchors: DocumentChatAnchorRead[] | undefined,
  anchor: DocumentChatAnchorRead,
): DocumentChatAnchorRead[] {
  return [anchor, ...(anchors ?? []).filter((item) => item.id !== anchor.id)];
}

export function removeChatAnchorsForThreadFromDocument(
  anchors: DocumentChatAnchorRead[] | undefined,
  threadId: CanonicalThreadId,
): DocumentChatAnchorRead[] | undefined {
  if (!anchors) {
    return undefined;
  }

  const next = anchors.filter((anchor) => anchor.thread_id !== threadId);
  return next.length === anchors.length ? anchors : next;
}

export function removeChatAnchorsForThreadFromCachedDocuments(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): void {
  queryClient.setQueriesData<DocumentChatAnchorRead[]>(
    { queryKey: queryKeys.documentChatAnchorsRoot(apiUrl) },
    (anchors) => removeChatAnchorsForThreadFromDocument(anchors, threadId),
  );
}

export async function invalidateChatAnchorMutationScope(
  queryClient: QueryClient,
  apiUrl: string,
  scope: ChatAnchorMutationScope,
): Promise<void> {
  if (scope.kind === "unknown") {
    await queryClient.invalidateQueries({
      queryKey: queryKeys.documentChatAnchorsRoot(apiUrl),
    });
    return;
  }

  await Promise.all(
    [...new Set(scope.documentIds)].map((documentId) =>
      queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
      }),
    ),
  );
}
