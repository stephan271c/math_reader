"use client";

import { useCallback, useMemo } from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];

interface UseProjectRouteActionsOptions {
  apiUrl: string;
  visibleProjectId: string;
  setProjectScopedRouteState: SetProjectScopedRouteState;
}

interface VisibleProjectScope {
  apiUrl: string;
  projectId: string;
}

export interface ProjectRouteActions {
  applyProjectDeleteRouteFallback: (input: {
    deletedProjectId: string;
    fallbackProjectId: string | null;
    requestApiUrl: string;
    visibleProjectIdAtRequest: string;
  }) => Promise<void>;
  selectProject: (projectId: string) => Promise<void>;
  selectProjectForNewThread: (projectId: string) => Promise<void>;
  selectProjectForVisibleScope: (
    projectId: string,
    requestScope: VisibleProjectScope,
  ) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
}

export function useProjectRouteActions({
  apiUrl,
  visibleProjectId,
  setProjectScopedRouteState,
}: UseProjectRouteActionsOptions): ProjectRouteActions {
  const visibleRouteRef = useLatestRef({
    apiUrl,
    projectId: visibleProjectId,
  });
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

  const selectProjectForNewThread = useCallback(
    async (nextProjectId: string) => {
      const routeUpdate = setProjectScopedRouteState({
        projectId: nextProjectId || null,
        threadId: null,
      });
      setWorkspaceActiveProjectId(nextProjectId || null);
      await routeUpdate;
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId],
  );

  const selectProjectThread = useCallback(
    async (nextProjectId: string, nextThreadId: string) => {
      const routeUpdate = setProjectScopedRouteState({
        projectId: nextProjectId || null,
        threadId: nextThreadId || null,
      });
      setWorkspaceActiveProjectId(nextProjectId || null);
      await routeUpdate;
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId],
  );

  const selectProjectForVisibleScope = useCallback(
    async (
      nextProjectId: string,
      requestScope: VisibleProjectScope,
    ): Promise<void> => {
      const visibleRoute = visibleRouteRef.current;
      if (
        visibleRoute.apiUrl !== requestScope.apiUrl ||
        visibleRoute.projectId !== requestScope.projectId
      ) {
        return;
      }
      await setProjectScopedRouteState({
        documentIds: null,
        projectId: nextProjectId || null,
        threadId: null,
      });
      const latestVisibleRoute = visibleRouteRef.current;
      if (
        latestVisibleRoute.apiUrl !== requestScope.apiUrl ||
        latestVisibleRoute.projectId !== requestScope.projectId
      ) {
        return;
      }
      setWorkspaceActiveProjectId(nextProjectId || null);
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId, visibleRouteRef],
  );

  const applyProjectDeleteRouteFallback = useCallback(
    async ({
      deletedProjectId,
      fallbackProjectId,
      requestApiUrl,
      visibleProjectIdAtRequest,
    }: {
      deletedProjectId: string;
      fallbackProjectId: string | null;
      requestApiUrl: string;
      visibleProjectIdAtRequest: string;
    }) => {
      const requestScope = {
        apiUrl: requestApiUrl,
        projectId: visibleProjectIdAtRequest,
      };
      const visibleRoute = visibleRouteRef.current;
      if (visibleRoute.apiUrl !== requestScope.apiUrl) {
        return;
      }
      if (requestScope.projectId) {
        if (visibleRoute.projectId !== deletedProjectId) {
          return;
        }
      } else if (visibleRoute.projectId) {
        return;
      }

      const nextProjectId = fallbackProjectId || null;
      const expectedVisibleProjectId = fallbackProjectId || "";
      await setProjectScopedRouteState({
        documentIds: null,
        projectId: nextProjectId,
        threadId: null,
      });
      const latestVisibleRoute = visibleRouteRef.current;
      if (
        latestVisibleRoute.apiUrl !== requestScope.apiUrl ||
        latestVisibleRoute.projectId !== expectedVisibleProjectId
      ) {
        return;
      }
      setWorkspaceActiveProjectId(nextProjectId);
    },
    [setProjectScopedRouteState, setWorkspaceActiveProjectId, visibleRouteRef],
  );

  return useMemo<ProjectRouteActions>(
    () => ({
      applyProjectDeleteRouteFallback,
      selectProject,
      selectProjectForNewThread,
      selectProjectForVisibleScope,
      selectProjectThread,
    }),
    [
      applyProjectDeleteRouteFallback,
      selectProject,
      selectProjectForNewThread,
      selectProjectForVisibleScope,
      selectProjectThread,
    ],
  );
}
