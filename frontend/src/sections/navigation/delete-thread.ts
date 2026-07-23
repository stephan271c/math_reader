import type { QueryClient } from "@tanstack/react-query";

import { deleteProjectChatThreadForApi } from "@/lib/api/chat";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import {
  invalidateProjectThreads,
  type ProjectThreadScope,
} from "@/lib/chat/threads/list-cache";

export type DeleteThreadRequest = ProjectThreadScope & {
  threadId: CanonicalThreadId;
};

export interface DeleteThreadOptions {
  afterDeleteConfirmed?: () => void;
  clearThreadId: () => Promise<void> | void;
  deleteThread?: typeof deleteProjectChatThreadForApi;
  getCurrentThreadId: () => string | null;
  queryClient: QueryClient;
  request: DeleteThreadRequest;
}

export async function deleteThreadWithCache({
  afterDeleteConfirmed,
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
    afterDeleteConfirmed?.();
  } catch (error) {
    try {
      await invalidateProjectThreads(queryClient, scope);
    } catch {
      // Backend delete failed; invalidation is best-effort and must not mask it.
    }
    throw error;
  }

  try {
    removeDeletedThreadFromCache(queryClient, request);
  } catch {
    // Backend delete succeeded; immediate Query cleanup is best-effort.
  }

  try {
    await invalidateProjectThreads(queryClient, scope);
  } catch {
    // Backend delete succeeded; directory invalidation is best-effort.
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
