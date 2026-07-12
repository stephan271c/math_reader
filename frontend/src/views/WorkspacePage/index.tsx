import { HydrationBoundary, type DehydratedState } from "@tanstack/react-query";

import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";
import { WorkspaceRuntime } from "./WorkspaceRuntime";

export function WorkspacePage({
  dehydratedState,
}: {
  dehydratedState: DehydratedState;
}) {
  return (
    <WorkspaceQueryClientProvider>
      <HydrationBoundary state={dehydratedState}>
        <WorkspaceRuntime />
      </HydrationBoundary>
    </WorkspaceQueryClientProvider>
  );
}
