"use client";

import { useMemo } from "react";

import type { ProjectRead } from "@/lib/backend-api";
import { resolveActiveProjectId } from "@/lib/projects";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { useProjects } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type WorkspaceRouteState = ReturnType<typeof useWorkspaceRouteState>;

export interface ActiveProjectIdentity {
  activeProjectId: string;
}

export interface ActiveProjectState extends ActiveProjectIdentity {
  activeProject: ProjectRead | null;
  apiUrl: string;
  hasProjectIdQuery: boolean;
  loading: boolean;
  projects: ProjectRead[];
  projectsQuery: ReturnType<typeof useProjects>;
  requestedProjectId: string;
  setProjectScopedRouteState: WorkspaceRouteState["setProjectScopedRouteState"];
}

export function useActiveProject(): ActiveProjectState {
  const {
    apiUrl,
    hasProjectIdQuery,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  } = useWorkspaceRouteState();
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
  const activeProject = useMemo(
    () => projects.find((project) => project.id === activeProjectId) ?? null,
    [activeProjectId, projects],
  );

  return {
    activeProject,
    activeProjectId,
    apiUrl,
    hasProjectIdQuery,
    loading:
      projectsQuery.isLoading ||
      (projectsQuery.isFetching && projects.length === 0),
    projects,
    projectsQuery,
    requestedProjectId,
    setProjectScopedRouteState,
  };
}
