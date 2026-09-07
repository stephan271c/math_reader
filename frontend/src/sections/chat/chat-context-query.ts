"use client";

import { useQuery } from "@tanstack/react-query";
import { getChatThreadContextForApi } from "@/lib/api/chat";
import type { ChatContextReadRoot } from "@/lib/api-client/types.gen";
import { queryKeys } from "@/lib/query-keys";
import type { ChatThreadPresentation } from "./runtime/chat-thread-presentation";

export type ChatContextQueryState = Readonly<{
  data: ChatContextReadRoot | undefined;
  error: boolean;
  fetching: boolean;
  loading: boolean;
}>;

export function useChatContextQuery(
  apiUrl: string,
  presentation: ChatThreadPresentation,
): ChatContextQueryState {
  const route = presentation.modelSelection.selected?.concreteRoute ?? null;
  const threadId = presentation.canonicalThreadId;
  const revision = presentation.canonicalRevision;
  const queryIsEnabled =
    presentation.hasAcceptedHumanMessage &&
    threadId !== null &&
    revision !== null &&
    route !== null;
  const query = useQuery({
    queryKey: queryIsEnabled
      ? queryKeys.threadContext(
          threadId,
          revision,
          route.providerSlug,
          route.remoteModelId,
        )
      : (["backend", "threads", "context", "disabled"] as const),
    queryFn: ({ signal }) => {
      if (!threadId || revision === null || !route) {
        throw new Error("Chat context identity is incomplete.");
      }
      return getChatThreadContextForApi(
        apiUrl,
        threadId,
        revision,
        route.providerSlug,
        route.remoteModelId,
        { signal },
      );
    },
    enabled: queryIsEnabled,
    placeholderData: undefined,
    retry: false,
  });
  return {
    data: query.data,
    error: query.isError,
    fetching: query.isFetching,
    loading:
      presentation.hasAcceptedHumanMessage &&
      (!queryIsEnabled || query.isPending),
  };
}

export function abbreviatedTokenCount(value: number): string {
  const absolute = Math.abs(value);
  const compact = (divisor: number, suffix: string) => {
    const scaled = value / divisor;
    const digits = Math.abs(scaled) >= 10 || Number.isInteger(scaled) ? 0 : 1;
    return `${scaled.toFixed(digits).replace(/\.0$/, "")}${suffix}`;
  };
  if (absolute >= 1_000_000) return compact(1_000_000, "m");
  if (absolute >= 1_000) return compact(1_000, "k");
  return value.toLocaleString();
}

export function contextUsagePercent(
  usedTokens: number,
  contextLimitTokens: number,
): number {
  return Math.round((usedTokens / contextLimitTokens) * 100);
}
