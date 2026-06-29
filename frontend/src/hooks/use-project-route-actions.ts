"use client";

import { useCallback, useMemo, useRef } from "react";

import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];

interface UseProjectRouteActionsOptions {
  apiUrl: string;
  setProjectScopedRouteState: SetProjectScopedRouteState;
}

export interface ProjectRouteActions {
  selectProject: (projectId: string) => Promise<void>;
  selectProjectForVisibleApi: (
    projectId: string,
    requestApiUrl: string,
  ) => Promise<boolean>;
}

export function useProjectRouteActions({
  apiUrl,
  setProjectScopedRouteState,
}: UseProjectRouteActionsOptions): ProjectRouteActions {
  const visibleApiUrlRef = useRef(apiUrl);
  visibleApiUrlRef.current = apiUrl;
  const setWorkspaceActiveProjectId = useWorkspaceStateStore(
    (state) => state.setActiveProjectId,
  );

  const selectProject = useCallback(
    async (nextProjectId: string) => {
      const routeUpdate = setProjectScopedRouteState({
        documentIds: null,
        projectId: nextProjectId || null,
        threadId: null,
      });
      setWorkspaceActiveProjectId(nextProjectId || null);
      await routeUpdate;
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId],
  );

  const selectProjectForVisibleApi = useCallback(
    async (nextProjectId: string, requestApiUrl: string): Promise<boolean> => {
      if (visibleApiUrlRef.current !== requestApiUrl) {
        return false;
      }
      await setProjectScopedRouteState({
        documentIds: null,
        projectId: nextProjectId || null,
        threadId: null,
      });
      if (visibleApiUrlRef.current !== requestApiUrl) {
        return false;
      }
      setWorkspaceActiveProjectId(nextProjectId || null);
      return true;
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId],
  );

  return useMemo<ProjectRouteActions>(
    () => ({
      selectProject,
      selectProjectForVisibleApi,
    }),
    [selectProject, selectProjectForVisibleApi],
  );
}
