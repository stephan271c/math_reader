import type { QueryClient, QueryFilters } from "@tanstack/react-query";

import type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
} from "@/lib/api/backend";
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

export function mergeDocumentChatAnchorPages(
  pages: readonly (ChatAnchorOverlayPageRead | undefined)[],
): ChatAnchorOverlayRead[] {
  const anchorsById = new Map<string, ChatAnchorOverlayRead>();
  for (const page of pages) {
    for (const anchor of page?.items ?? []) {
      if (!anchorsById.has(anchor.id)) {
        anchorsById.set(anchor.id, anchor);
      }
    }
  }
  return [...anchorsById.values()];
}

export function removeChatAnchorsForThreadFromDocument(
  anchors: ChatAnchorOverlayRead[] | undefined,
  threadId: CanonicalThreadId,
): ChatAnchorOverlayRead[] | undefined {
  if (!anchors) {
    return undefined;
  }

  const filtered = anchors.filter((anchor) => anchor.thread_id !== threadId);
  return filtered.length === anchors.length ? anchors : filtered;
}

export function removeChatAnchorsForThreadFromCachedDocuments(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): void {
  queryClient.setQueriesData<ChatAnchorOverlayRead[]>(
    { queryKey: queryKeys.documentChatAnchorsRoot(apiUrl) },
    (anchors) => removeChatAnchorsForThreadFromDocument(anchors, threadId),
  );
}

export async function invalidateChatAnchorMutationScope(
  queryClient: QueryClient,
  apiUrl: string,
  scope: ChatAnchorMutationScope,
): Promise<void> {
  const queryFilter = chatAnchorMutationQueryFilter(apiUrl, scope);
  if (!queryFilter) return;

  await queryClient.cancelQueries(queryFilter);
  await queryClient.invalidateQueries(queryFilter);
}

function chatAnchorMutationQueryFilter(
  apiUrl: string,
  scope: ChatAnchorMutationScope,
): QueryFilters | null {
  const queryKey = queryKeys.documentChatAnchorsRoot(apiUrl);
  if (scope.kind === "unknown") {
    return { queryKey };
  }

  const pageIndexesByDocument = new Map<string, Set<number>>();
  for (const { documentId, pageIndex } of scope.targets) {
    const pageIndexes = pageIndexesByDocument.get(documentId) ?? new Set();
    pageIndexes.add(pageIndex);
    pageIndexesByDocument.set(documentId, pageIndexes);
  }
  if (pageIndexesByDocument.size === 0) {
    return null;
  }

  return {
    queryKey,
    predicate: ({ queryKey }) => {
      const documentId = queryKey[3];
      const pageStart = queryKey[5];
      const pageEnd = queryKey[6];
      const affectedPageIndexes =
        typeof documentId === "string"
          ? pageIndexesByDocument.get(documentId)
          : undefined;
      return (
        affectedPageIndexes !== undefined &&
        typeof pageStart === "number" &&
        typeof pageEnd === "number" &&
        [...affectedPageIndexes].some(
          (pageIndex) => pageStart <= pageIndex && pageIndex <= pageEnd,
        )
      );
    },
  };
}
