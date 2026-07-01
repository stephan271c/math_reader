import type { QueryClient } from "@tanstack/react-query";

import type { DocumentRead } from "@/lib/backend-api";
import { removeChatAnchorsForThreadFromCachedDocuments } from "@/lib/chat-anchor-cache";
import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  removeProjectThread,
  type ProjectThreadScope,
} from "@/lib/thread-list-cache";

export type DeletedThreadCacheScope = ProjectThreadScope & {
  threadId: string;
};

export type DeletedProjectCacheScope = {
  apiUrl: string;
  projectId: string;
};

function removeThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
): void {
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.threadMessages(apiUrl, threadId),
  });
}

function removeDocumentCaches(
  queryClient: QueryClient,
  apiUrl: string,
  documentId: string,
): void {
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
  });
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.documentStatementCatalog(apiUrl, documentId),
  });
  queryClient.removeQueries({
    queryKey: queryKeys.documentStatementDetailsRoot(apiUrl, documentId),
  });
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
}

export function removeDeletedProjectFromCache(
  queryClient: QueryClient,
  scope: DeletedProjectCacheScope,
): void {
  const documents =
    queryClient.getQueryData<DocumentRead[]>(
      queryKeys.projectDocuments(scope.apiUrl, scope.projectId),
    ) ?? [];
  const threads =
    queryClient.getQueryData<ChatThread[]>(
      queryKeys.projectThreads(scope.apiUrl, scope.projectId),
    ) ?? [];

  for (const thread of threads) {
    removeThreadMessages(queryClient, scope.apiUrl, thread.id);
  }
  for (const document of documents) {
    removeDocumentCaches(queryClient, scope.apiUrl, document.id);
  }

  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.projectDocuments(scope.apiUrl, scope.projectId),
  });
  queryClient.removeQueries({
    exact: true,
    queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
  });
}
