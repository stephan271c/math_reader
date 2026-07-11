import type {
  ProjectScopedRouteState,
  ProjectScopedRouteStateUpdater,
  ProjectScopedRouteStateUpdate,
} from "@/hooks/use-workspace-route-state";

export type RouteCommitOutcome = "committed" | "rejected" | "stale";

export interface WorkspaceRouteCommitRequest {
  isCurrent: () => boolean;
  update: (
    currentRoute: Parameters<ProjectScopedRouteStateUpdater>[0],
  ) => ProjectScopedRouteState | null;
}

export interface WorkspaceNavigationRouteAdapter {
  commit: (request: WorkspaceRouteCommitRequest) => Promise<RouteCommitOutcome>;
}

const NO_ROUTE_CHANGE: ProjectScopedRouteState = {};

export function createWorkspaceNavigationRouteAdapter(
  setRouteState: (
    next: ProjectScopedRouteStateUpdate,
  ) => Promise<URLSearchParams>,
): WorkspaceNavigationRouteAdapter {
  return {
    async commit({ isCurrent, update }) {
      let decision: RouteCommitOutcome = "rejected";

      await setRouteState((currentRoute) => {
        if (!isCurrent()) {
          decision = "stale";
          return NO_ROUTE_CHANGE;
        }

        const nextRoute = update(currentRoute);
        if (nextRoute === null) {
          decision = "rejected";
          return NO_ROUTE_CHANGE;
        }

        decision = "committed";
        return nextRoute;
      });

      return decision;
    },
  };
}
