"use client";

import { useMemo } from "react";

import type { ProjectRead } from "@/lib/api/backend";
import { resolveActiveProjectId } from "@/lib/projects";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { useProjects } from "@/hooks/use-server-state";
import type { WorkspaceRouteState } from "@/hooks/use-workspace-route-state";

export interface ActiveProjectIdentity {
  activeProjectId: string;
}

export interface ActiveProjectState extends ActiveProjectIdentity {
  loading: boolean;
  projects: ProjectRead[];
  projectsLoaded: boolean;
  requestedProjectId: string;
}

export function useActiveProject(
  apiUrl: string,
  routeState: Pick<WorkspaceRouteState, "hasProjectIdQuery" | "projectId">,
): ActiveProjectState {
  const { hasProjectIdQuery, projectId: requestedProjectId } = routeState;
  const persistedProjectId = useWorkspaceStateStore(
    (state) => state.activeProjectId,
  );
  const projectsQuery = useProjects(apiUrl);
  const projects = useMemo(
    () => projectsQuery.data ?? [],
    [projectsQuery.data],
  );
  const activeProjectId = useMemo(
    () =>
      resolveActiveProjectId({
        hasProjectIdQuery,
        persistedProjectId,
        projects,
        requestedProjectId,
      }),
    [hasProjectIdQuery, persistedProjectId, projects, requestedProjectId],
  );
  return {
    activeProjectId,
    loading:
      projectsQuery.isLoading ||
      (projectsQuery.isFetching && projects.length === 0),
    projects,
    projectsLoaded: projectsQuery.data !== undefined,
    requestedProjectId,
  };
}
