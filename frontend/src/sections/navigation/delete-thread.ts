import type { QueryClient } from "@tanstack/react-query";

import { deleteProjectChatThreadForApi } from "@/lib/chat-api";
import { removeChatAnchorsForThreadFromCachedDocuments } from "@/lib/chat-anchor-cache";
import {
  invalidateProjectThreads,
  removeProjectThread,
  type ProjectThreadScope,
} from "@/lib/thread-list-cache";

export type DeleteThreadRequest = ProjectThreadScope & {
  threadId: string;
};

export interface DeleteThreadOptions {
  clearThreadId: () => Promise<void> | void;
  deleteThread?: typeof deleteProjectChatThreadForApi;
  getCurrentThreadId: () => string | null;
  queryClient: QueryClient;
  request: DeleteThreadRequest;
}

export async function deleteThreadWithCache({
  clearThreadId,
  deleteThread = deleteProjectChatThreadForApi,
  getCurrentThreadId,
  queryClient,
  request,
}: DeleteThreadOptions): Promise<void> {
  const scope = { apiUrl: request.apiUrl, projectId: request.projectId };
  if (!scope.apiUrl || !scope.projectId) {
    throw new Error("No active project is selected.");
  }
  if (!request.threadId) {
    throw new Error("No thread is selected.");
  }

  try {
    await deleteThread(request.apiUrl, request.projectId, request.threadId);
  } catch (error) {
    try {
      await invalidateProjectThreads(queryClient, scope);
    } catch {
      // Backend delete failed; invalidation is best-effort and must not mask it.
    }
    throw error;
  }

  try {
    removeProjectThread(queryClient, scope, request.threadId);
    removeChatAnchorsForThreadFromCachedDocuments(
      queryClient,
      request.apiUrl,
      request.threadId,
    );
    if (getCurrentThreadId() === request.threadId) {
      await clearThreadId();
    }
  } catch {
    try {
      await invalidateProjectThreads(queryClient, scope);
    } catch {
      // Backend delete succeeded; cleanup invalidation is best-effort.
    }
  }
}
