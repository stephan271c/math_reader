import type { QueryClient } from "@tanstack/react-query";

import type { SavedArtifactDisplayData } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";

/** A committed receipt owns its project, regardless of the visible chat. */
export async function refreshSavedArtifact(
  queryClient: QueryClient,
  receipt: SavedArtifactDisplayData,
): Promise<void> {
  await Promise.all([
    queryClient.invalidateQueries({
      exact: true,
      queryKey: queryKeys.projectArtifacts(receipt.project_id),
    }),
    queryClient.invalidateQueries({
      exact: true,
      queryKey: queryKeys.projectArtifact(
        receipt.project_id,
        receipt.artifact_id,
      ),
    }),
  ]);
}
