import type { QueryClient } from "@tanstack/react-query";

import { listProjectChatThreadsForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";

export type ProjectThreadScope = {
  apiUrl: string;
  projectId: string;
};

function hasProjectThreadScope(scope: ProjectThreadScope): boolean {
  return Boolean(scope.apiUrl && scope.projectId);
}

export function upsertProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  thread: ChatThread,
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }
  if (thread.project_id !== scope.projectId) {
    throw new Error(
      `Cannot add thread "${thread.id}" from project "${thread.project_id}" to project "${scope.projectId}".`,
    );
  }

  queryClient.setQueryData<ChatThread[]>(
    queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    (threads) => [
      thread,
      ...(threads ?? []).filter((item) => item.id !== thread.id),
    ],
  );
}

export function removeProjectThread(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
  threadId: string,
): void {
  if (!hasProjectThreadScope(scope)) {
    return;
  }

  queryClient.setQueryData<ChatThread[]>(
    queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    (threads) => {
      if (!threads) {
        return undefined;
      }
      const next = threads.filter((thread) => thread.id !== threadId);
      return next.length === threads.length ? threads : next;
    },
  );
}

export function invalidateProjectThreads(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
): Promise<void> {
  if (!hasProjectThreadScope(scope)) {
    return Promise.resolve();
  }

  return queryClient.invalidateQueries({
    exact: true,
    queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
  });
}

export function fetchProjectThreads(
  queryClient: QueryClient,
  scope: ProjectThreadScope,
): Promise<ChatThread[]> {
  if (!hasProjectThreadScope(scope)) {
    return Promise.resolve([]);
  }

  return queryClient.fetchQuery({
    queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    queryFn: ({ signal }) =>
      listProjectChatThreadsForApi(scope.apiUrl, scope.projectId, { signal }),
    staleTime: 0,
  });
}
