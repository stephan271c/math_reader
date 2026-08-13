import type { QueryClient, QueryKey } from "@tanstack/react-query";

import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";

/** Invalidate registry-derived UI data after a committed backend mutation. */
export async function invalidateLlmCatalogsBestEffort(
  queryClient: QueryClient,
  apiUrl: string,
  additionalKeys: readonly QueryKey[] = [],
): Promise<void> {
  const results = await Promise.allSettled([
    queryClient.invalidateQueries({
      exact: true,
      queryKey: queryKeys.llmChatModelCatalog(apiUrl),
    }),
    ...additionalKeys.map((queryKey) =>
      queryClient.invalidateQueries({ queryKey }),
    ),
  ]);
  for (const result of results) {
    if (result.status === "rejected") {
      logApiError("Failed to refresh model catalog cache", result.reason);
    }
  }
}
