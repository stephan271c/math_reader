import type { QueryClient, QueryFilters } from "@tanstack/react-query";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { removeChatAnchorsForThreadFromCachedDocuments } from "@/lib/chat/threads/anchor-cache";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";
import {
  projectThreadsFromCachedQueryData,
  removeProjectThread,
  type ProjectThreadScope,
} from "@/lib/chat/threads/list-cache";

export type DeletedThreadCacheScope = ProjectThreadScope & {
  threadId: CanonicalThreadId;
};

export type DeletedProjectCacheScope = {
  apiUrl: string;
  projectId: string;
};

function removeThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): void {
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.threadMessages(apiUrl, threadId),
  });
}

function removeSingleChatThread(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
): void {
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.chatThread(apiUrl, threadId),
  });
}

function removeThreadSelectionHighlights(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
  threadId: CanonicalThreadId,
): void {
  emptyAndRemoveSelectionHighlights(queryClient, {
    queryKey: queryKeys.threadSelectionHighlightsRoot(
      apiUrl,
      projectId,
      threadId,
    ),
  });
}

function emptyAndRemoveSelectionHighlights(
  queryClient: QueryClient,
  filters: QueryFilters,
): void {
  queryClient.setQueriesData(filters, []);
  queryClient.removeQueries(filters);
}

function removeProjectSelectionHighlights(
  queryClient: QueryClient,
  scope: DeletedProjectCacheScope,
): void {
  const root = queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId);
  emptyAndRemoveSelectionHighlights(queryClient, {
    queryKey: root,
    predicate: (query) =>
      typeof query.queryKey[root.length] === "string" &&
      query.queryKey[root.length + 1] === "selection-highlights",
  });
}

export function removeDocumentCaches(
  queryClient: QueryClient,
  apiUrl: string,
  documentId: string,
): void {
  queryClient.removeQueries({
    queryKey: queryKeys.documentChatAnchorsForDocument(apiUrl, documentId),
  });
  queryClient.removeQueries({
    predicate: (query) => {
      const markerIndex = query.queryKey.indexOf("selection-highlights");
      return (
        query.queryKey[1] === apiUrl &&
        markerIndex >= 0 &&
        query.queryKey[markerIndex + 1] === documentId
      );
    },
  });
  queryClient.removeQueries({
    queryKey: queryKeys.documentStatementCitationTargetsRoot(
      apiUrl,
      documentId,
    ),
  });
}

function cachedSingleProjectThreads(
  queryClient: QueryClient,
  scope: DeletedProjectCacheScope,
): ChatThread[] {
  const threads: ChatThread[] = [];
  for (const [queryKey, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: ["backend", scope.apiUrl, "threads"],
  })) {
    if (
      queryKey.length !== 4 ||
      !cachedData ||
      typeof cachedData !== "object" ||
      !("id" in cachedData) ||
      !("project_id" in cachedData)
    ) {
      continue;
    }
    const thread = cachedData as ChatThread;
    if (thread.project_id === scope.projectId) {
      threads.push(thread);
    }
  }
  return threads;
}

function cachedProjectThreads(
  queryClient: QueryClient,
  scope: DeletedProjectCacheScope,
): ChatThreadSummary[] {
  const threadsById = new Map<string, ChatThreadSummary>();
  for (const [, cachedData] of queryClient.getQueriesData<unknown>({
    queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
  })) {
    for (const thread of projectThreadsFromCachedQueryData(cachedData)) {
      threadsById.set(thread.id, thread);
    }
  }
  for (const thread of cachedSingleProjectThreads(queryClient, scope)) {
    threadsById.set(thread.id, thread);
  }
  return [...threadsById.values()];
}

export function removeDeletedThreadFromCache(
  queryClient: QueryClient,
  scope: DeletedThreadCacheScope,
): void {
  removeProjectThread(queryClient, scope, scope.threadId);
  removeThreadMessages(queryClient, scope.apiUrl, scope.threadId);
  removeChatAnchorsForThreadFromCachedDocuments(
    queryClient,
    scope.apiUrl,
    scope.threadId,
  );
  removeThreadSelectionHighlights(
    queryClient,
    scope.apiUrl,
    scope.projectId,
    scope.threadId,
  );
}

export function removeDeletedProjectFromCache(
  queryClient: QueryClient,
  scope: DeletedProjectCacheScope,
): void {
  const documents =
    queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments(scope.apiUrl, scope.projectId),
    ) ?? [];
  const threads = cachedProjectThreads(queryClient, scope);

  removeProjectSelectionHighlights(queryClient, scope);
  for (const thread of threads) {
    removeSingleChatThread(queryClient, scope.apiUrl, thread.id);
    removeThreadMessages(queryClient, scope.apiUrl, thread.id);
  }
  for (const document of documents) {
    removeDocumentCaches(queryClient, scope.apiUrl, document.id);
  }

  queryClient.removeQueries({
    queryKey: queryKeys.projectDocuments(scope.apiUrl, scope.projectId),
  });
  queryClient.removeQueries({
    queryKey: queryKeys.projectThreadsRoot(scope.apiUrl, scope.projectId),
  });
}
