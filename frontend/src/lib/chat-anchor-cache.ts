import type { DocumentChatAnchorRead } from "@/lib/backend-api";

export type ChatAnchorsByDocument = Record<string, DocumentChatAnchorRead[]>;

export function removeChatAnchorsForThreadFromCache(
  cache: ChatAnchorsByDocument,
  threadId: string,
): ChatAnchorsByDocument {
  let changed = false;
  const next: ChatAnchorsByDocument = {};

  for (const [documentId, anchors] of Object.entries(cache)) {
    const filtered = anchors.filter((anchor) => anchor.thread_id !== threadId);
    next[documentId] = filtered;
    if (filtered.length !== anchors.length) {
      changed = true;
    }
  }

  return changed ? next : cache;
}
