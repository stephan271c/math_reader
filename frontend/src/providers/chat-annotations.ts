"use client";

import { useMemo, useSyncExternalStore } from "react";
import { chatDraftStore, EMPTY_CHAT_DRAFT } from "@/lib/chat/drafts";

export { chatDraftStore } from "@/lib/chat/drafts";
export type {
  ChatAnnotation,
  ChatAnnotationLocator,
  ChatDraftScope,
  PendingChatAnnotation,
} from "@/lib/chat/drafts";

export function useChatDraft(projectId: string, threadId: string | null) {
  const draftId = useSyncExternalStore(
    chatDraftStore.subscribe,
    () => chatDraftStore.scope(projectId, threadId).draftId,
    () => threadId ?? "local:ssr",
  );
  const scope = useMemo(() => ({ projectId, draftId }), [projectId, draftId]);
  const snapshot = useSyncExternalStore(
    chatDraftStore.subscribe,
    () => chatDraftStore.getSnapshot(scope),
    () => EMPTY_CHAT_DRAFT,
  );
  return { ...snapshot, scope, store: chatDraftStore };
}
