import React, { Suspense } from "react";
import { WorkspacePage } from "@/views/WorkspacePage";
import {
  loadInitialWorkspaceQueryState,
  type WorkspaceSearchParams,
} from "@/lib/initial-workspace-data";

export const dynamic = "force-dynamic";

export default async function DemoPage({
  searchParams,
}: {
  searchParams: Promise<WorkspaceSearchParams>;
}): Promise<React.ReactNode> {
  const resolvedSearchParams = await searchParams;

  return (
    <Suspense fallback={<WorkspaceLoading />}>
      <WorkspaceWithInitialData searchParams={resolvedSearchParams} />
    </Suspense>
  );
}

async function WorkspaceWithInitialData({
  searchParams,
}: {
  searchParams: WorkspaceSearchParams;
}) {
  const dehydratedState = await loadInitialWorkspaceQueryState(searchParams);

  return <WorkspacePage dehydratedState={dehydratedState} />;
}

function WorkspaceLoading() {
  return (
    <div className="flex h-screen w-full items-center justify-center bg-workspace-gradient">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200/50 border-t-slate-800" />
        <p className="text-sm font-medium tracking-tight text-slate-600">
          Loading workspace...
        </p>
      </div>
    </div>
  );
}
