import type { QueryClient, QueryKey } from "@tanstack/react-query";

import type { DocumentChatAnchorRead } from "@/lib/backend-api";

export function removeChatAnchorsForThreadFromDocument(
  anchors: DocumentChatAnchorRead[] | undefined,
  threadId: string,
): DocumentChatAnchorRead[] | undefined {
  if (!anchors) {
    return undefined;
  }

  const next = anchors.filter((anchor) => anchor.thread_id !== threadId);
  return next.length === anchors.length ? anchors : next;
}

export function isDocumentChatAnchorsQueryKey(
  queryKey: QueryKey,
  apiUrl: string,
): boolean {
  return (
    queryKey.length === 5 &&
    queryKey[0] === "backend" &&
    queryKey[1] === apiUrl &&
    queryKey[2] === "documents" &&
    typeof queryKey[3] === "string" &&
    queryKey[4] === "chat-anchors"
  );
}

export function removeChatAnchorsForThreadFromCachedDocuments(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
): void {
  queryClient.setQueriesData<DocumentChatAnchorRead[]>(
    {
      predicate: (query) =>
        isDocumentChatAnchorsQueryKey(query.queryKey, apiUrl),
    },
    (anchors) => removeChatAnchorsForThreadFromDocument(anchors, threadId),
  );
}
