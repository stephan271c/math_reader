"use client";

import { useCallback, useMemo } from "react";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import type {
  ProjectScopedRouteState,
  WorkspaceRouteValues,
  useWorkspaceRouteState,
} from "@/hooks/use-workspace-route-state";

type SetProjectScopedRouteState = ReturnType<
  typeof useWorkspaceRouteState
>["setProjectScopedRouteState"];
type ThreadRouteSelection = { projectId: string; threadId: string };

interface UseProjectRouteActionsOptions {
  apiUrl: string;
  visibleProjectId: string;
  setProjectScopedRouteState: SetProjectScopedRouteState;
  resolveThreadProjectId?: (
    threadId: string,
  ) => Promise<string | null> | string | null;
}

interface VisibleProjectScope {
  apiUrl: string;
  projectId: string;
}

let projectRouteActionSequence = 0;
const NO_ROUTE_CHANGE: ProjectScopedRouteState = {};

export interface ProjectRouteActions {
  applyProjectDeleteRouteFallback: (input: {
    deletedProjectId: string;
    fallbackProjectId: string | null;
    requestApiUrl: string;
    visibleProjectIdAtRequest: string;
  }) => Promise<void>;
  cancelPendingRouteAction: () => void;
  clearThreadForCurrentProject: () => Promise<void>;
  selectProject: (projectId: string) => Promise<void>;
  selectProjectForNewThread: (projectId: string) => Promise<void>;
  selectProjectForVisibleScope: (
    projectId: string,
    requestScope: VisibleProjectScope,
  ) => Promise<void>;
  selectProjectThread: (projectId: string, threadId: string) => Promise<void>;
  selectThreadById: (threadId: string) => Promise<ThreadRouteSelection | null>;
  repairSelectedThreadProject: (
    projectId: string,
    threadId: string,
  ) => Promise<void>;
}

export function useProjectRouteActions({
  apiUrl,
  resolveThreadProjectId,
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

  const beginRouteAction = useCallback(() => {
    projectRouteActionSequence += 1;
    return projectRouteActionSequence;
  }, []);

  const isCurrentRouteAction = useCallback(
    (actionSequence: number) => projectRouteActionSequence === actionSequence,
    [],
  );

  const cancelPendingRouteAction = useCallback(() => {
    beginRouteAction();
  }, [beginRouteAction]);

  const writeProjectRoute = useCallback(
    async ({
      actionSequence,
      canCommitRoute,
      canCommitWorkspace,
      nextWorkspaceProjectId,
      routeState,
    }: {
      actionSequence?: number;
      canCommitRoute?: (currentRouteState: WorkspaceRouteValues) => boolean;
      canCommitWorkspace?: () => boolean;
      nextWorkspaceProjectId?: string | null;
      routeState: ProjectScopedRouteState;
    }) => {
      const routeActionSequence = actionSequence ?? beginRouteAction();
      let routeCommitted = false;
      await setProjectScopedRouteState((currentRouteState) => {
        if (!isCurrentRouteAction(routeActionSequence)) {
          return NO_ROUTE_CHANGE;
        }
        if (canCommitRoute && !canCommitRoute(currentRouteState)) {
          return NO_ROUTE_CHANGE;
        }
        routeCommitted = true;
        return routeState;
      });
      if (!routeCommitted) {
        return false;
      }
      if (!isCurrentRouteAction(routeActionSequence)) {
        return false;
      }
      if (canCommitWorkspace && !canCommitWorkspace()) {
        return false;
      }
      if (nextWorkspaceProjectId !== undefined) {
        setWorkspaceActiveProjectId(nextWorkspaceProjectId);
      }
      return true;
    },
    [
      beginRouteAction,
      isCurrentRouteAction,
      setProjectScopedRouteState,
      setWorkspaceActiveProjectId,
    ],
  );

  const selectProject = useCallback(
    async (nextProjectId: string) => {
      await writeProjectRoute({
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [writeProjectRoute],
  );

  const selectProjectForNewThread = useCallback(
    async (nextProjectId: string) => {
      await writeProjectRoute({
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [writeProjectRoute],
  );

  const selectProjectThread = useCallback(
    async (nextProjectId: string, nextThreadId: string) => {
      await writeProjectRoute({
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          projectId: nextProjectId || null,
          threadId: nextThreadId || null,
        },
      });
    },
    [writeProjectRoute],
  );

  const selectThreadById = useCallback(
    async (nextThreadId: string) => {
      const actionSequence = beginRouteAction();
      const threadId = nextThreadId || null;
      if (!threadId) {
        await writeProjectRoute({
          actionSequence,
          routeState: {
            threadId: null,
          },
        });
        return null;
      }
      if (!resolveThreadProjectId) {
        throw new Error("selectThreadById requires a thread project resolver.");
      }
      const projectId = await resolveThreadProjectId(threadId);
      if (!projectId) {
        return null;
      }
      const committed = await writeProjectRoute({
        actionSequence,
        nextWorkspaceProjectId: projectId || null,
        routeState: {
          projectId: projectId || null,
          threadId,
        },
      });
      return committed ? { projectId, threadId } : null;
    },
    [beginRouteAction, resolveThreadProjectId, writeProjectRoute],
  );

  const clearThreadForCurrentProject = useCallback(async () => {
    await writeProjectRoute({
      routeState: {
        threadId: null,
      },
    });
  }, [writeProjectRoute]);

  const repairSelectedThreadProject = useCallback(
    async (nextProjectId: string, nextThreadId: string) => {
      await writeProjectRoute({
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: nextThreadId || null,
        },
      });
    },
    [writeProjectRoute],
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
      await writeProjectRoute({
        canCommitRoute: (currentRouteState) =>
          currentRouteState.apiUrl === requestScope.apiUrl &&
          currentRouteState.projectId === requestScope.projectId,
        canCommitWorkspace: () => {
          const latestVisibleRoute = visibleRouteRef.current;
          return (
            latestVisibleRoute.apiUrl === requestScope.apiUrl &&
            latestVisibleRoute.projectId === requestScope.projectId
          );
        },
        nextWorkspaceProjectId: nextProjectId || null,
        routeState: {
          documentIds: null,
          projectId: nextProjectId || null,
          threadId: null,
        },
      });
    },
    [visibleRouteRef, writeProjectRoute],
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
      await writeProjectRoute({
        canCommitRoute: (currentRouteState) => {
          if (currentRouteState.apiUrl !== requestScope.apiUrl) {
            return false;
          }
          if (requestScope.projectId) {
            return currentRouteState.projectId === deletedProjectId;
          }
          return !currentRouteState.projectId;
        },
        canCommitWorkspace: () => {
          const latestVisibleRoute = visibleRouteRef.current;
          return (
            latestVisibleRoute.apiUrl === requestScope.apiUrl &&
            latestVisibleRoute.projectId === expectedVisibleProjectId
          );
        },
        nextWorkspaceProjectId: nextProjectId,
        routeState: {
          documentIds: null,
          projectId: nextProjectId,
          threadId: null,
        },
      });
    },
    [visibleRouteRef, writeProjectRoute],
  );

  return useMemo<ProjectRouteActions>(
    () => ({
      applyProjectDeleteRouteFallback,
      cancelPendingRouteAction,
      clearThreadForCurrentProject,
      repairSelectedThreadProject,
      selectProject,
      selectProjectForNewThread,
      selectProjectForVisibleScope,
      selectProjectThread,
      selectThreadById,
    }),
    [
      applyProjectDeleteRouteFallback,
      cancelPendingRouteAction,
      clearThreadForCurrentProject,
      repairSelectedThreadProject,
      selectProject,
      selectProjectForNewThread,
      selectProjectForVisibleScope,
      selectProjectThread,
      selectThreadById,
    ],
  );
}
