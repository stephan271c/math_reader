import type { Query, QueryClient } from "@tanstack/react-query";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";

export type ThreadSelectionHighlightMutationScope =
  | Readonly<{
      kind: "exact";
      targets: readonly Readonly<{ documentId: string; pageIndex: number }>[];
    }>
  | Readonly<{ kind: "unknown" }>;

function exactRangePredicate(
  root: readonly unknown[],
  targets: ThreadSelectionHighlightMutationScope & { kind: "exact" },
) {
  return (query: Query) => {
    const key = query.queryKey;
    if (!root.every((part, index) => key[index] === part)) return false;
    const documentId = key[root.length];
    const pageMarker = key[root.length + 1];
    const pageStart = key[root.length + 2];
    const pageEnd = key[root.length + 3];
    if (
      typeof documentId !== "string" ||
      pageMarker !== "pages" ||
      typeof pageStart !== "number" ||
      typeof pageEnd !== "number"
    ) {
      return false;
    }
    return targets.targets.some(
      (target) =>
        target.documentId === documentId &&
        pageStart <= target.pageIndex &&
        target.pageIndex <= pageEnd,
    );
  };
}

/** Cancel stale geometry before invalidating the committed mutation scope. */
export async function invalidateThreadSelectionHighlightMutationScope(
  queryClient: QueryClient,
  input: Readonly<{
    apiUrl: string;
    projectId: string;
    scope: ThreadSelectionHighlightMutationScope;
    threadId: CanonicalThreadId;
  }>,
): Promise<void> {
  const root = queryKeys.threadSelectionHighlightsRoot(
    input.apiUrl,
    input.projectId,
    input.threadId,
  );
  const filters =
    input.scope.kind === "exact"
      ? { predicate: exactRangePredicate(root, input.scope) }
      : { queryKey: root };
  await queryClient.cancelQueries(filters);
  if (input.scope.kind === "unknown") {
    queryClient.setQueriesData(filters, []);
  }
  await queryClient.invalidateQueries(filters);
}
