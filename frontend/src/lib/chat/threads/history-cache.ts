import type { QueryClient } from "@tanstack/react-query";

import { listChatThreadMessageTailForApi } from "@/lib/api/chat";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread, PdfChatMessage } from "@/lib/chat/types";
import {
  projectThreadInfiniteData,
  type ProjectThreadInfiniteData,
  type ProjectThreadPaginationConfig,
  type ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";

export const SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY =
  "selectedHistory" as const;

// Stable cache contract shared by server prefetching and the selected-project
// history query. Keep this key aligned with the infinite-query options.
export const SELECTED_PROJECT_THREAD_HISTORY_PAGINATION = {
  appendLimit: 11,
  appendVisibleCount: 10,
  initialLimit: 51,
  initialVisibleCount: 50,
} satisfies ProjectThreadPaginationConfig;

export const SELECTED_PROJECT_THREAD_HISTORY_PROFILE = {
  key: SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  pagination: SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
} satisfies ProjectThreadPaginationProfile;

export function selectedProjectThreadHistoryInfiniteKey(
  apiUrl: string,
  projectId: string,
) {
  return queryKeys.projectThreadsInfinite(
    apiUrl,
    projectId,
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  );
}

export function selectedProjectThreadHistoryInfiniteData(
  threads: ChatThread[],
): ProjectThreadInfiniteData {
  return projectThreadInfiniteData(
    SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
    threads,
  );
}

export type CleanChatHistorySettlement = Readonly<{
  completedAssistantMessageId: string;
  fromMessageId: string;
  requireExistingMessage: boolean;
}>;

type ChatMessageTailFetcher = (
  apiUrl: string,
  threadId: CanonicalThreadId,
  fromMessageId: string,
) => Promise<PdfChatMessage[]>;

export async function reconcileCleanChatHistory(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: CanonicalThreadId,
  settlement: CleanChatHistorySettlement,
  fetchTail: ChatMessageTailFetcher = listChatThreadMessageTailForApi,
): Promise<PdfChatMessage[]> {
  const tail = await fetchTail(apiUrl, threadId, settlement.fromMessageId);
  if (
    tail.at(0)?.id !== settlement.fromMessageId ||
    !tail.some(
      (message) =>
        message.role === "assistant" &&
        message.id === settlement.completedAssistantMessageId,
    ) ||
    new Set(tail.map((message) => message.id)).size !== tail.length
  ) {
    throw new Error("Canonical chat tail did not match the completed stream.");
  }

  const key = queryKeys.threadMessages(apiUrl, threadId);
  const current = queryClient.getQueryData<PdfChatMessage[]>(key) ?? [];
  const startIndex = current.findIndex(
    (message) => message.id === settlement.fromMessageId,
  );
  if (startIndex < 0 && settlement.requireExistingMessage) {
    throw new Error("Canonical chat tail start is missing from the cache.");
  }
  const reconciled = [
    ...current.slice(0, startIndex < 0 ? current.length : startIndex),
    ...tail,
  ];
  queryClient.setQueryData(key, reconciled);
  return reconciled;
}
