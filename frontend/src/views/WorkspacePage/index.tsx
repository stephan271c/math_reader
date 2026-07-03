"use client";

import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";
import { WorkspaceRuntime } from "./WorkspaceRuntime";

export function WorkspacePage({
  initialData,
}: {
  initialData?: InitialWorkspaceData | null;
}) {
  return (
    <WorkspaceQueryClientProvider initialData={initialData}>
      <WorkspaceRuntime />
    </WorkspaceQueryClientProvider>
  );
}
