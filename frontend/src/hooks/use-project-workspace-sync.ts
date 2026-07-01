"use client";

import { useEffect } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";

export function useProjectWorkspaceSync() {
  const {
    activeProjectId,
    projects,
    projectsQuery,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const pruneWorkspaceProjects = useWorkspaceStateStore(
    (state) => state.pruneProjects,
  );
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );

  useEffect(() => {
    if (projectsQuery.data === undefined) {
      return;
    }
    const validProjectIds = projects.map((project) => project.id);
    pruneWorkspaceProjects(validProjectIds);
    setWorkspaceActiveProjectId(activeProjectId || null);
  }, [
    activeProjectId,
    projects,
    projectsQuery.data,
    pruneWorkspaceProjects,
    setWorkspaceActiveProjectId,
  ]);

  useEffect(() => {
    if (
      projectsQuery.data === undefined ||
      requestedProjectId === activeProjectId
    ) {
      return;
    }
    void setProjectScopedRouteState({
      documentIds: null,
      projectId: activeProjectId || null,
      threadId: null,
    });
  }, [
    activeProjectId,
    projectsQuery.data,
    requestedProjectId,
    setProjectScopedRouteState,
  ]);
}
