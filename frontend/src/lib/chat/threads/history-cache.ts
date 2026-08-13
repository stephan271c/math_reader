import type { LlmRouteRefSchema } from "@/lib/api-client/types.gen";
import type { ChatThreadSummary, PdfChatMessage } from "@/lib/chat/types";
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

export type CanonicalChatHistory = Readonly<{
  canonicalRevision: number;
  hasMoreOlder: boolean;
  lastAdmittedModelRoute: LlmRouteRefSchema | null;
  messages: PdfChatMessage[];
  olderCursor: string | null;
}>;

export type CanonicalChatHistoryPage = Readonly<{
  canonicalRevision: number;
  hasMore: boolean;
  lastAdmittedModelRoute: LlmRouteRefSchema | null;
  messages: PdfChatMessage[];
  nextCursor: string | null;
}>;

export class CanonicalHistoryRevisionGapError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CanonicalHistoryRevisionGapError";
  }
}

function assertUniqueMessageIds(messages: readonly PdfChatMessage[]): void {
  if (new Set(messages.map((message) => message.id)).size !== messages.length) {
    throw new CanonicalHistoryRevisionGapError(
      "Canonical chat history contains duplicate message IDs.",
    );
  }
}

export function canonicalHistoryFromPage(
  page: CanonicalChatHistoryPage,
): CanonicalChatHistory {
  assertUniqueMessageIds(page.messages);
  return {
    canonicalRevision: page.canonicalRevision,
    hasMoreOlder: page.hasMore,
    lastAdmittedModelRoute: page.lastAdmittedModelRoute,
    messages: page.messages,
    olderCursor: page.nextCursor,
  };
}

export function newestCanonicalHistory(
  current: CanonicalChatHistory | undefined,
  incoming: CanonicalChatHistory,
  requiredCanonicalRevision = -1,
): CanonicalChatHistory {
  const newest =
    current && current.canonicalRevision >= incoming.canonicalRevision
      ? current
      : incoming;
  if (newest.canonicalRevision < requiredCanonicalRevision) {
    throw new CanonicalHistoryRevisionGapError(
      `Canonical chat history revision ${newest.canonicalRevision} is below required revision ${requiredCanonicalRevision}.`,
    );
  }
  return newest;
}

/** Prepend one older page without allowing it to replace a newer suffix. */
export function prependCanonicalHistoryPage(
  current: CanonicalChatHistory,
  page: CanonicalChatHistoryPage,
  requestedCursor: string,
): CanonicalChatHistory {
  if (requestedCursor !== current.olderCursor) {
    throw new CanonicalHistoryRevisionGapError(
      "Canonical older-page response is out of order.",
    );
  }
  if (page.canonicalRevision !== current.canonicalRevision) {
    throw new CanonicalHistoryRevisionGapError(
      "Canonical older-page response belongs to a different revision.",
    );
  }
  const currentIds = new Set(current.messages.map((message) => message.id));
  if (page.messages.some((message) => currentIds.has(message.id))) {
    throw new CanonicalHistoryRevisionGapError(
      "Canonical older-page response overlaps the loaded history.",
    );
  }
  const messages = [...page.messages, ...current.messages];
  assertUniqueMessageIds(messages);
  return {
    canonicalRevision: current.canonicalRevision,
    hasMoreOlder: page.hasMore,
    lastAdmittedModelRoute: current.lastAdmittedModelRoute,
    messages,
    olderCursor: page.nextCursor,
  };
}
