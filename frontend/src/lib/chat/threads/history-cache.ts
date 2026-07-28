import type { ChatThreadSummary } from "@/lib/chat/types";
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
  threads: ChatThreadSummary[],
): ProjectThreadInfiniteData {
  return projectThreadInfiniteData(
    SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
    threads,
  );
}
