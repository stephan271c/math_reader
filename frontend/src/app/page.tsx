import React, { Suspense } from "react";
import { redirect } from "next/navigation";
import { WorkspacePage } from "@/views/WorkspacePage";
import {
  loadInitialWorkspaceQueryState,
  type WorkspaceSearchParams,
} from "@/lib/workspace/initial-data";
import { serverBackendUrl } from "@/lib/server/backend-url";

export const dynamic = "force-dynamic";

export default async function DemoPage({
  searchParams,
}: {
  searchParams: Promise<WorkspaceSearchParams>;
}): Promise<React.ReactNode> {
  const resolvedSearchParams = await searchParams;
  if (Object.hasOwn(resolvedSearchParams, "apiUrl")) {
    redirect(canonicalWorkspacePath(resolvedSearchParams));
  }

  return (
    <Suspense fallback={<WorkspaceLoading />}>
      <WorkspaceWithInitialData searchParams={resolvedSearchParams} />
    </Suspense>
  );
}

function canonicalWorkspacePath(searchParams: WorkspaceSearchParams): string {
  const canonical = new URLSearchParams();
  for (const [key, value] of Object.entries(searchParams)) {
    if (key === "apiUrl" || value === undefined) continue;
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) canonical.append(key, item);
  }
  const query = canonical.toString();
  return query ? `/?${query}` : "/";
}

async function WorkspaceWithInitialData({
  searchParams,
}: {
  searchParams: WorkspaceSearchParams;
}) {
  const dehydratedState = await loadInitialWorkspaceQueryState(
    searchParams,
    serverBackendUrl(),
  );

  return <WorkspacePage dehydratedState={dehydratedState} />;
}

function WorkspaceLoading() {
  return (
    <div className="flex h-screen w-full items-center justify-center bg-workspace-gradient">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-border/50 border-t-foreground" />
        <p className="text-sm font-medium tracking-tight text-muted-foreground">
          Loading workspace…
        </p>
      </div>
    </div>
  );
}
