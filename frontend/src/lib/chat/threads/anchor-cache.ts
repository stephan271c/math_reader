import type { QueryClient } from "@tanstack/react-query";

import type { ChatAnchorOverlayPageRead } from "@/lib/api/backend";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";

export type ChatAnchorMutationScope =
  | Readonly<{
      kind: "exact";
      targets: readonly Readonly<{
        documentId: string;
        pageIndex: number;
      }>[];
    }>
  | Readonly<{ kind: "unknown" }>;

export function removeChatAnchorsForThreadFromDocument(
  page: ChatAnchorOverlayPageRead | undefined,
  threadId: CanonicalThreadId,
): ChatAnchorOverlayPageRead | undefined {
  if (!page) {
    return undefined;
  }

  const items = page.items.filter((anchor) => anchor.thread_id !== threadId);
  return items.length === page.items.length ? page : { ...page, items };
}

export function removeChatAnchorsForThreadFromCachedDocuments(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): void {
  queryClient.setQueriesData<ChatAnchorOverlayPageRead>(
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
    [
      ...new Map(
        scope.targets.map((target) => [
          `${target.documentId}:${target.pageIndex}`,
          target,
        ]),
      ).values(),
    ].map(({ documentId, pageIndex }) =>
      queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.documentChatAnchors(
          apiUrl,
          documentId,
          pageIndex,
          pageIndex,
        ),
      }),
    ),
  );
}
