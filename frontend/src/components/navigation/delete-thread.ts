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

  try {
    await deleteThread(request.apiUrl, request.projectId, request.threadId);
    removeProjectThread(queryClient, scope, request.threadId);
    removeChatAnchorsForThreadFromCachedDocuments(
      queryClient,
      request.apiUrl,
      request.threadId,
    );
    if (getCurrentThreadId() === request.threadId) {
      await clearThreadId();
    }
  } catch (error) {
    await invalidateProjectThreads(queryClient, scope);
    throw error;
  }
}
