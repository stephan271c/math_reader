import type { ProjectRead } from "@/lib/backend-api";
import type {
  ProjectScopedRouteState,
  WorkspaceRouteValues,
} from "@/hooks/use-workspace-route-state";
import type {
  RouteCommitOutcome,
  WorkspaceNavigationRouteAdapter,
} from "./workspace-navigation-route-adapter";

export type SelectedProjectDetailContent = "thread-history" | "documents";
export type SelectedProjectHighlightedTab = "chats" | "documents" | null;

export type NavigationPresentation =
  | { view: "projects" }
  | {
      view: "project";
      projectId: string;
      content: SelectedProjectDetailContent;
      highlightedTab: SelectedProjectHighlightedTab;
    };

export type NavigationPresentationAction =
  | { type: "return-to-projects" }
  | { projectId: string; type: "show-project-documents" }
  | { projectId: string; type: "show-project-threads" }
  | { projectId: string; type: "show-project-new-thread" }
  | { projectId: string; type: "show-header-new-chat" };

export const INITIAL_NAVIGATION_PRESENTATION: NavigationPresentation = {
  view: "projects",
};

export function transitionNavigationPresentation(
  current: NavigationPresentation,
  action: NavigationPresentationAction,
): NavigationPresentation {
  switch (action.type) {
    case "return-to-projects":
      return { view: "projects" };
    case "show-project-documents":
      return {
        view: "project",
        projectId: action.projectId,
        content: "documents",
        highlightedTab: "documents",
      };
    case "show-project-threads":
      return {
        view: "project",
        projectId: action.projectId,
        content: "thread-history",
        highlightedTab: "chats",
      };
    case "show-project-new-thread":
      return {
        view: "project",
        projectId: action.projectId,
        content: "thread-history",
        highlightedTab: null,
      };
    case "show-header-new-chat":
      return current.view === "project" &&
        current.projectId === action.projectId
        ? {
            view: "project",
            projectId: action.projectId,
            content: "thread-history",
            highlightedTab: null,
          }
        : current;
  }
}

export type NavigationCommandOutcome = RouteCommitOutcome | "failed";

export interface VisibleWorkspaceScope {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}

declare const selectionCaptureBrand: unique symbol;
export type ProjectSelectionCapture = {
  readonly [selectionCaptureBrand]: true;
};

declare const deleteCaptureBrand: unique symbol;
export type ProjectDeleteCapture = {
  readonly [deleteCaptureBrand]: true;
};

type NavigationIntent = Readonly<object>;

interface ProjectSelectionCaptureData {
  intent: NavigationIntent;
  kind: "select-created-project" | "select-ensured-project";
  requestApiUrl: string;
  requestScope: VisibleWorkspaceScope;
}

interface ProjectDeleteCaptureData {
  intent: NavigationIntent | null;
  requestScope: VisibleWorkspaceScope;
  deletedProjectId: string;
}

interface RouteCommand {
  activeProjectId?: string | null;
  errorMessage: string;
  guard?: (currentRoute: WorkspaceRouteValues) => boolean;
  intent: NavigationIntent;
  presentation?: NavigationPresentationAction;
  resetChatSurface?: boolean;
  routeState: ProjectScopedRouteState;
  sourceScope?: VisibleWorkspaceScope;
}

export interface WorkspaceNavigationCoordinatorPorts {
  commitRoute: WorkspaceNavigationRouteAdapter["commit"];
  logFailure: (message: string, error: unknown) => void;
  readLatestRoute: () => VisibleWorkspaceScope;
  resetChatSurface: () => void;
  resolveThreadProjectId: (
    apiUrl: string,
    threadId: string,
  ) => Promise<string | null>;
  setActiveProjectId: (projectId: string | null) => void;
  transitionPresentation: (action: NavigationPresentationAction) => void;
}

export class WorkspaceNavigationCoordinator {
  #ports: WorkspaceNavigationCoordinatorPorts;
  #currentIntent: NavigationIntent = Object.freeze({});
  #bufferedActiveProjectConvergence: {
    projectId: string | null;
  } | null = null;
  #lastActiveProjectPreference: string | null | undefined;
  readonly #pendingPreferenceOwners = new Set<RouteCommand>();
  readonly #selectionCaptures = new WeakMap<
    ProjectSelectionCapture,
    ProjectSelectionCaptureData
  >();
  readonly #deleteCaptures = new WeakMap<
    ProjectDeleteCapture,
    ProjectDeleteCaptureData
  >();

  constructor(ports: WorkspaceNavigationCoordinatorPorts) {
    this.#ports = ports;
  }

  updatePorts(ports: WorkspaceNavigationCoordinatorPorts): void {
    this.#ports = ports;
  }

  #beginIntent(): NavigationIntent {
    const intent = Object.freeze({});
    this.#currentIntent = intent;
    return intent;
  }

  #isCurrent(intent: NavigationIntent): boolean {
    return this.#currentIntent === intent;
  }

  #setActiveProjectPreference(projectId: string | null): void {
    const nextProjectId = projectId || null;
    if (this.#lastActiveProjectPreference === nextProjectId) {
      return;
    }
    this.#lastActiveProjectPreference = nextProjectId;
    this.#ports.setActiveProjectId(nextProjectId);
  }

  #handleFailure(
    intent: NavigationIntent,
    message: string,
    error: unknown,
  ): "failed" | "stale" {
    if (!this.#isCurrent(intent)) {
      return "stale";
    }
    this.#ports.logFailure(message, error);
    return "failed";
  }

  #finishPreferenceOwnership(
    command: RouteCommand,
    outcome: NavigationCommandOutcome,
  ): void {
    if (command.activeProjectId === undefined) {
      return;
    }

    this.#pendingPreferenceOwners.delete(command);
    if (outcome === "committed") {
      this.#bufferedActiveProjectConvergence = null;
      return;
    }
    if (this.#hasCurrentPreferenceOwner()) {
      return;
    }

    const bufferedConvergence = this.#bufferedActiveProjectConvergence;
    if (!bufferedConvergence) {
      return;
    }
    const { projectId } = bufferedConvergence;
    this.#bufferedActiveProjectConvergence = null;
    this.#setActiveProjectPreference(projectId);
  }

  #hasCurrentPreferenceOwner(): boolean {
    for (const command of this.#pendingPreferenceOwners) {
      if (this.#isCurrent(command.intent)) {
        return true;
      }
    }
    return false;
  }

  async #commit(command: RouteCommand): Promise<NavigationCommandOutcome> {
    if (command.activeProjectId !== undefined) {
      this.#pendingPreferenceOwners.add(command);
    }
    let outcome: NavigationCommandOutcome = "stale";
    try {
      let routeOutcome: RouteCommitOutcome;
      try {
        routeOutcome = await this.#ports.commitRoute({
          isCurrent: () => this.#isCurrent(command.intent),
          update: (currentRoute) =>
            (command.sourceScope &&
              !routeMatchesVisibleScope(currentRoute, command.sourceScope)) ||
            (command.guard && !command.guard(currentRoute))
              ? null
              : command.routeState,
        });
      } catch (error) {
        outcome = this.#handleFailure(
          command.intent,
          command.errorMessage,
          error,
        );
        return outcome;
      }

      if (routeOutcome !== "committed") {
        outcome = routeOutcome;
        return outcome;
      }
      if (!this.#isCurrent(command.intent)) {
        outcome = "stale";
        return outcome;
      }

      if (command.activeProjectId !== undefined) {
        this.#setActiveProjectPreference(command.activeProjectId);
      }
      if (command.resetChatSurface) {
        this.#ports.resetChatSurface();
      }
      if (command.presentation) {
        this.#ports.transitionPresentation(command.presentation);
      }
      outcome = "committed";
      return outcome;
    } finally {
      this.#finishPreferenceOwnership(command, outcome);
    }
  }

  selectProject(projectId: string): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    const nextProjectId = projectId || null;
    return this.#commit({
      activeProjectId: nextProjectId,
      errorMessage: "Failed to select project",
      intent,
      routeState: {
        documentIds: null,
        projectId: nextProjectId,
        threadId: null,
      },
    });
  }

  selectProjectThread(
    projectId: string,
    threadId: string,
  ): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    return this.#commit({
      activeProjectId: projectId || null,
      errorMessage: "Failed to select project thread",
      intent,
      presentation: { projectId, type: "show-project-threads" },
      routeState: {
        projectId: projectId || null,
        threadId: threadId || null,
      },
    });
  }

  startNewThreadInProject(
    projectId: string,
  ): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    return this.#commit({
      activeProjectId: projectId || null,
      errorMessage: "Failed to start project thread",
      intent,
      presentation: { projectId, type: "show-project-new-thread" },
      resetChatSurface: true,
      routeState: { projectId: projectId || null, threadId: null },
    });
  }

  startNewChat(projectId: string): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    return this.#commit({
      activeProjectId: projectId ? projectId : undefined,
      errorMessage: "Failed to start new chat",
      intent,
      presentation: projectId
        ? { projectId, type: "show-header-new-chat" }
        : undefined,
      resetChatSurface: true,
      routeState: projectId
        ? { projectId, threadId: null }
        : { threadId: null },
    });
  }

  async selectThreadById(threadId: string): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    if (!threadId) {
      return this.#commit({
        errorMessage: "Failed to select thread",
        intent,
        routeState: { threadId: null },
      });
    }

    const requestRoute = this.#ports.readLatestRoute();
    let projectId: string | null;
    try {
      projectId = await this.#ports.resolveThreadProjectId(
        requestRoute.apiUrl,
        threadId,
      );
    } catch (error) {
      return this.#handleFailure(intent, "Failed to select thread", error);
    }
    if (!this.#isCurrent(intent)) {
      return "stale";
    }
    if (!projectId) {
      return "rejected";
    }

    return this.#commit({
      activeProjectId: projectId,
      errorMessage: "Failed to select thread",
      intent,
      presentation: { projectId, type: "show-project-threads" },
      routeState: { projectId, threadId },
      sourceScope: requestRoute,
    });
  }

  clearThreadForCurrentProject(): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    return this.#commit({
      errorMessage: "Failed to clear selected thread",
      intent,
      routeState: { threadId: null },
      sourceScope: this.#ports.readLatestRoute(),
    });
  }

  clearThreadForDeletedThread(input: {
    projectId: string;
    threadId: string;
  }): Promise<NavigationCommandOutcome> {
    const requestScope = this.#ports.readLatestRoute();
    if (
      requestScope.projectId !== input.projectId ||
      requestScope.threadId !== input.threadId
    ) {
      return Promise.resolve("rejected");
    }
    const intent = this.#beginIntent();
    return this.#commit({
      errorMessage: "Failed to clear deleted thread",
      guard: (currentRoute) =>
        currentRoute.apiUrl === requestScope.apiUrl &&
        currentRoute.projectId === input.projectId &&
        currentRoute.threadId === input.threadId,
      intent,
      routeState: { threadId: null },
    });
  }

  normalizeActiveProjectRoute(input: {
    activeProjectId: string;
    requestedProjectId: string;
  }): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    const requestApiUrl = this.#ports.readLatestRoute().apiUrl;
    return this.#commit({
      activeProjectId: input.activeProjectId || null,
      errorMessage: "Failed to normalize active project route",
      guard: (currentRoute) =>
        currentRoute.apiUrl === requestApiUrl &&
        currentRoute.projectId === input.requestedProjectId,
      intent,
      routeState: {
        documentIds: null,
        projectId: input.activeProjectId || null,
        threadId: null,
      },
    });
  }

  repairSelectedThreadProject(input: {
    projectId: string;
    threadId: string;
  }): Promise<NavigationCommandOutcome> {
    const intent = this.#beginIntent();
    const requestScope = this.#ports.readLatestRoute();
    return this.#commit({
      activeProjectId: input.projectId || null,
      errorMessage: "Failed to repair selected thread project",
      intent,
      presentation: {
        projectId: input.projectId,
        type: "show-project-threads",
      },
      routeState: {
        documentIds: null,
        projectId: input.projectId || null,
        threadId: input.threadId || null,
      },
      sourceScope: requestScope,
    });
  }

  syncSelectedDocumentIds(input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }): Promise<NavigationCommandOutcome> {
    const latestRoute = this.#ports.readLatestRoute();
    if (!sameVisibleScope(latestRoute, input.visibleScope)) {
      return Promise.resolve("rejected");
    }
    const intent = this.#currentIntent;
    return this.#commit({
      errorMessage: "Failed to sync selected documents",
      guard: (currentRoute) =>
        currentRoute.apiUrl === input.visibleScope.apiUrl &&
        currentRoute.projectId === input.visibleScope.projectId &&
        (currentRoute.threadId ?? null) === input.visibleScope.threadId,
      intent,
      routeState: { documentIds: input.documentIds },
    });
  }

  captureProjectSelection(input: {
    kind: ProjectSelectionCaptureData["kind"];
    requestApiUrl: string;
  }): ProjectSelectionCapture {
    const capture = Object.freeze({}) as ProjectSelectionCapture;
    this.#selectionCaptures.set(capture, {
      intent: this.#beginIntent(),
      kind: input.kind,
      requestApiUrl: input.requestApiUrl,
      requestScope: this.#ports.readLatestRoute(),
    });
    return capture;
  }

  completeProjectSelection(
    project: ProjectRead,
    capture: ProjectSelectionCapture | null,
  ): Promise<NavigationCommandOutcome> {
    if (!capture) {
      return Promise.resolve("rejected");
    }
    const data = this.#selectionCaptures.get(capture);
    if (!data) {
      return Promise.resolve("rejected");
    }
    if (!this.#isCurrent(data.intent)) {
      return Promise.resolve("stale");
    }
    if (data.requestApiUrl !== data.requestScope.apiUrl) {
      return Promise.resolve("rejected");
    }
    const latestRoute = this.#ports.readLatestRoute();
    if (latestRoute.apiUrl !== data.requestScope.apiUrl) {
      return Promise.resolve("stale");
    }
    if (!sameProjectScope(latestRoute, data.requestScope)) {
      return Promise.resolve("rejected");
    }

    return this.#commit({
      activeProjectId: project.id || null,
      errorMessage:
        data.kind === "select-created-project"
          ? "Failed to select created project"
          : "Failed to select ensured project",
      guard: (currentRoute) =>
        currentRoute.apiUrl === data.requestScope.apiUrl &&
        currentRoute.projectId === data.requestScope.projectId,
      intent: data.intent,
      routeState: {
        documentIds: null,
        projectId: project.id || null,
        threadId: null,
      },
    });
  }

  captureProjectDelete(deletedProjectId: string): ProjectDeleteCapture {
    const requestScope = this.#ports.readLatestRoute();
    const capture = Object.freeze({}) as ProjectDeleteCapture;
    this.#deleteCaptures.set(capture, {
      deletedProjectId,
      intent:
        requestScope.projectId === deletedProjectId
          ? this.#beginIntent()
          : null,
      requestScope,
    });
    return capture;
  }

  completeProjectDelete(
    capture: ProjectDeleteCapture,
    fallbackProjectId: string | null,
  ): Promise<NavigationCommandOutcome> {
    const data = this.#deleteCaptures.get(capture);
    if (!data || !data.intent) {
      return Promise.resolve("rejected");
    }
    if (!this.#isCurrent(data.intent)) {
      return Promise.resolve("stale");
    }
    if (!sameProjectScope(this.#ports.readLatestRoute(), data.requestScope)) {
      return Promise.resolve("rejected");
    }

    const nextProjectId = fallbackProjectId || null;
    return this.#commit({
      activeProjectId: nextProjectId,
      errorMessage: "Failed to apply deleted project fallback",
      guard: (currentRoute) =>
        currentRoute.apiUrl === data.requestScope.apiUrl &&
        currentRoute.projectId === data.deletedProjectId,
      intent: data.intent,
      routeState: {
        documentIds: null,
        projectId: nextProjectId,
        threadId: null,
      },
    });
  }

  showProjectThreadHistory(projectId: string): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({
      projectId,
      type: "show-project-threads",
    });
  }

  openProjectDocuments(projectId: string): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({
      projectId,
      type: "show-project-documents",
    });
  }

  returnToProjectList(): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({ type: "return-to-projects" });
  }

  convergeActiveProjectPreference(projectId: string): void {
    const nextProjectId = projectId || null;
    if (this.#hasCurrentPreferenceOwner()) {
      this.#bufferedActiveProjectConvergence = {
        projectId: nextProjectId,
      };
      return;
    }
    this.#bufferedActiveProjectConvergence = null;
    this.#setActiveProjectPreference(nextProjectId);
  }
}

function sameProjectScope(
  left: VisibleWorkspaceScope,
  right: VisibleWorkspaceScope,
): boolean {
  return left.apiUrl === right.apiUrl && left.projectId === right.projectId;
}

function sameVisibleScope(
  left: VisibleWorkspaceScope,
  right: VisibleWorkspaceScope,
): boolean {
  return sameProjectScope(left, right) && left.threadId === right.threadId;
}

function routeMatchesVisibleScope(
  route: WorkspaceRouteValues,
  scope: VisibleWorkspaceScope,
): boolean {
  return (
    route.apiUrl === scope.apiUrl &&
    route.projectId === scope.projectId &&
    (route.threadId ?? null) === scope.threadId
  );
}
