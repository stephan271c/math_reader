import type { QueryClient } from "@tanstack/react-query";

import { deleteProjectChatThreadForApi } from "@/lib/chat-api";
import { removeDeletedThreadFromCache } from "@/lib/destructive-query-cache";
import {
  invalidateProjectThreads,
  type ProjectThreadScope,
} from "@/lib/thread-list-cache";

export type DeleteThreadRequest = ProjectThreadScope & {
  threadId: string;
};

type RetireRunsForThread = (scope: DeleteThreadRequest) => unknown;

export interface DeleteThreadOptions {
  clearThreadId: () => Promise<void> | void;
  deleteThread?: typeof deleteProjectChatThreadForApi;
  getCurrentThreadId: () => string | null;
  queryClient: QueryClient;
  request: DeleteThreadRequest;
  retireRunsForThread: RetireRunsForThread;
}

export async function deleteThreadWithCache({
  clearThreadId,
  deleteThread = deleteProjectChatThreadForApi,
  getCurrentThreadId,
  queryClient,
  request,
  retireRunsForThread,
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
    retireRunsForThread(request);
    removeDeletedThreadFromCache(queryClient, request);
    await invalidateProjectThreads(queryClient, scope);
  } catch {
    try {
      await invalidateProjectThreads(queryClient, scope);
    } catch {
      // Backend delete succeeded; Query cleanup invalidation is best-effort.
    }
  }

  if (getCurrentThreadId() !== request.threadId) {
    return;
  }

  try {
    await clearThreadId();
  } catch {
    // Backend delete succeeded; route cleanup is best-effort.
  }
}
