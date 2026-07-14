import type { ProjectRead } from "@/lib/api/backend";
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
      content: SelectedProjectDetailContent;
      highlightedTab: SelectedProjectHighlightedTab;
    };

export type NavigationPresentationAction =
  | { type: "return-to-projects" }
  | { type: "show-project-documents" }
  | { type: "show-project-threads" }
  | { type: "show-project-new-thread" }
  | { type: "show-header-new-chat" };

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
        content: "documents",
        highlightedTab: "documents",
      };
    case "show-project-threads":
      return {
        view: "project",
        content: "thread-history",
        highlightedTab: "chats",
      };
    case "show-project-new-thread":
      return {
        view: "project",
        content: "thread-history",
        highlightedTab: null,
      };
    case "show-header-new-chat":
      return current.view === "project"
        ? {
            view: "project",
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

interface NavigationCurrentness {
  current(): boolean;
}

const visibleScopeCaptureBrand: unique symbol = Symbol("visible-scope-capture");

export type VisibleScopeCapture = Readonly<
  NavigationCurrentness & {
    [visibleScopeCaptureBrand]: object;
    scope: VisibleWorkspaceScope;
  }
>;

export type ProjectSelectionCapture = Readonly<
  VisibleScopeCapture & {
    kind: "select-created-project" | "select-ensured-project";
    requestApiUrl: string;
  }
>;

export type ProjectDeleteCapture = Readonly<
  VisibleScopeCapture & {
    deletedProjectId: string;
  }
>;

type NavigationIntent = Readonly<object>;

interface RouteCommand {
  currentness: NavigationCurrentness;
  errorMessage: string;
  guard?: (currentRoute: WorkspaceRouteValues) => boolean;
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
  transitionPresentation: (action: NavigationPresentationAction) => void;
}

export class WorkspaceNavigationCoordinator {
  #captureIssuer = Object.freeze({});
  #ports: WorkspaceNavigationCoordinatorPorts;
  #currentIntent: NavigationIntent = Object.freeze({});

  constructor(ports: WorkspaceNavigationCoordinatorPorts) {
    this.#ports = ports;
  }

  updatePorts(ports: WorkspaceNavigationCoordinatorPorts): void {
    this.#ports = ports;
  }

  #currentness(intent: NavigationIntent): NavigationCurrentness {
    return Object.freeze({
      current: () => this.#currentIntent === intent,
    });
  }

  #beginIntent(): NavigationCurrentness {
    const intent = Object.freeze({});
    this.#currentIntent = intent;
    return this.#currentness(intent);
  }

  #captureCurrentIntent(): NavigationCurrentness {
    return this.#currentness(this.#currentIntent);
  }

  #captureVisibleScope(
    currentness: NavigationCurrentness,
    scope = this.#ports.readLatestRoute(),
  ): VisibleScopeCapture {
    return Object.freeze({
      [visibleScopeCaptureBrand]: this.#captureIssuer,
      current: currentness.current,
      scope: Object.freeze({ ...scope }),
    });
  }

  #ownsCapture(capture: VisibleScopeCapture): boolean {
    return capture[visibleScopeCaptureBrand] === this.#captureIssuer;
  }

  #handleFailure(
    currentness: NavigationCurrentness,
    message: string,
    error: unknown,
  ): "failed" | "stale" {
    if (!currentness.current()) {
      return "stale";
    }
    this.#ports.logFailure(message, error);
    return "failed";
  }

  async #commit(
    command: RouteCommand,
    onCommitted?: () => void,
  ): Promise<NavigationCommandOutcome> {
    let routeOutcome: RouteCommitOutcome;
    try {
      routeOutcome = await this.#ports.commitRoute({
        isCurrent: command.currentness.current,
        update: (currentRoute) =>
          (command.sourceScope &&
            !routeMatchesVisibleScope(currentRoute, command.sourceScope)) ||
          (command.guard && !command.guard(currentRoute))
            ? null
            : command.routeState,
      });
    } catch (error) {
      return this.#handleFailure(
        command.currentness,
        command.errorMessage,
        error,
      );
    }

    if (routeOutcome !== "committed") {
      return routeOutcome;
    }
    if (!command.currentness.current()) {
      return "stale";
    }

    onCommitted?.();
    return "committed";
  }

  selectProject(projectId: string): Promise<NavigationCommandOutcome> {
    const nextProjectId = projectId || null;
    return this.#commit({
      currentness: this.#beginIntent(),
      errorMessage: "Failed to select project",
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
    return this.#commit(
      {
        currentness: this.#beginIntent(),
        errorMessage: "Failed to select project thread",
        routeState: {
          projectId: projectId || null,
          threadId: threadId || null,
        },
      },
      () =>
        this.#ports.transitionPresentation({ type: "show-project-threads" }),
    );
  }

  startNewThreadInProject(
    projectId: string,
  ): Promise<NavigationCommandOutcome> {
    return this.#commit(
      {
        currentness: this.#beginIntent(),
        errorMessage: "Failed to start project thread",
        routeState: { projectId: projectId || null, threadId: null },
      },
      () => {
        this.#ports.resetChatSurface();
        this.#ports.transitionPresentation({
          type: "show-project-new-thread",
        });
      },
    );
  }

  startNewChat(projectId: string): Promise<NavigationCommandOutcome> {
    const currentness = this.#beginIntent();
    const currentRoute = this.#ports.readLatestRoute();
    const resetChatAndUpdatePresentation = () => {
      this.#ports.resetChatSurface();
      if (projectId) {
        this.#ports.transitionPresentation({ type: "show-header-new-chat" });
      }
    };

    if (
      currentRoute.threadId === null &&
      (!projectId || currentRoute.projectId === projectId)
    ) {
      resetChatAndUpdatePresentation();
      return Promise.resolve("committed");
    }

    return this.#commit(
      {
        currentness,
        errorMessage: "Failed to start new chat",
        routeState: projectId
          ? { projectId, threadId: null }
          : { threadId: null },
      },
      resetChatAndUpdatePresentation,
    );
  }

  async selectThreadById(threadId: string): Promise<NavigationCommandOutcome> {
    const currentness = this.#beginIntent();
    if (!threadId) {
      return this.#commit({
        currentness,
        errorMessage: "Failed to select thread",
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
      return this.#handleFailure(currentness, "Failed to select thread", error);
    }
    if (!currentness.current()) {
      return "stale";
    }
    if (!projectId) {
      return "rejected";
    }

    return this.#commit(
      {
        currentness,
        errorMessage: "Failed to select thread",
        routeState: { projectId, threadId },
        sourceScope: requestRoute,
      },
      () =>
        this.#ports.transitionPresentation({ type: "show-project-threads" }),
    );
  }

  clearThreadForCurrentProject(): Promise<NavigationCommandOutcome> {
    return this.#commit({
      currentness: this.#beginIntent(),
      errorMessage: "Failed to clear selected thread",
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
    return this.#commit({
      currentness: this.#beginIntent(),
      errorMessage: "Failed to clear deleted thread",
      routeState: { threadId: null },
      sourceScope: requestScope,
    });
  }

  normalizeActiveProjectRoute(input: {
    activeProjectId: string;
    requestedProjectId: string;
  }): Promise<NavigationCommandOutcome> {
    const requestApiUrl = this.#ports.readLatestRoute().apiUrl;
    return this.#commit({
      currentness: this.#beginIntent(),
      errorMessage: "Failed to normalize active project route",
      guard: (currentRoute) =>
        currentRoute.apiUrl === requestApiUrl &&
        currentRoute.projectId === input.requestedProjectId,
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
    return this.#commit(
      {
        currentness: this.#beginIntent(),
        errorMessage: "Failed to repair selected thread project",
        routeState: {
          documentIds: null,
          projectId: input.projectId || null,
          threadId: input.threadId || null,
        },
        sourceScope: this.#ports.readLatestRoute(),
      },
      () =>
        this.#ports.transitionPresentation({ type: "show-project-threads" }),
    );
  }

  syncSelectedDocumentIds(input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }): Promise<NavigationCommandOutcome> {
    if (!sameVisibleScope(this.#ports.readLatestRoute(), input.visibleScope)) {
      return Promise.resolve("rejected");
    }
    return this.#commit({
      currentness: this.#captureCurrentIntent(),
      errorMessage: "Failed to sync selected documents",
      routeState: { documentIds: input.documentIds },
      sourceScope: input.visibleScope,
    });
  }

  captureProjectSelection(input: {
    kind: ProjectSelectionCapture["kind"];
    requestApiUrl: string;
  }): ProjectSelectionCapture {
    const capture = this.#captureVisibleScope(this.#beginIntent());
    return Object.freeze({
      ...capture,
      kind: input.kind,
      requestApiUrl: input.requestApiUrl,
    });
  }

  completeProjectSelection(
    project: ProjectRead,
    capture: ProjectSelectionCapture | null,
  ): Promise<NavigationCommandOutcome> {
    if (
      !capture ||
      !this.#ownsCapture(capture) ||
      capture.requestApiUrl !== capture.scope.apiUrl
    ) {
      return Promise.resolve("rejected");
    }
    const scopeOutcome = this.#captureScopeOutcome(capture);
    if (scopeOutcome) {
      return Promise.resolve(scopeOutcome);
    }

    return this.#commit({
      currentness: capture,
      errorMessage:
        capture.kind === "select-created-project"
          ? "Failed to select created project"
          : "Failed to select ensured project",
      routeState: {
        documentIds: null,
        projectId: project.id || null,
        threadId: null,
      },
      sourceScope: capture.scope,
    });
  }

  captureProjectDelete(deletedProjectId: string): ProjectDeleteCapture {
    const scope = this.#ports.readLatestRoute();
    const capture = this.#captureVisibleScope(
      scope.projectId === deletedProjectId
        ? this.#beginIntent()
        : this.#captureCurrentIntent(),
      scope,
    );
    return Object.freeze({
      ...capture,
      deletedProjectId,
    });
  }

  completeProjectDelete(
    capture: ProjectDeleteCapture,
    fallbackProjectId: string | null,
  ): Promise<NavigationCommandOutcome> {
    if (
      !this.#ownsCapture(capture) ||
      capture.scope.projectId !== capture.deletedProjectId
    ) {
      return Promise.resolve("rejected");
    }
    const scopeOutcome = this.#captureScopeOutcome(capture);
    if (scopeOutcome) {
      return Promise.resolve(scopeOutcome);
    }

    return this.#commit({
      currentness: capture,
      errorMessage: "Failed to apply deleted project fallback",
      routeState: {
        documentIds: null,
        projectId: fallbackProjectId || null,
        threadId: null,
      },
      sourceScope: capture.scope,
    });
  }

  #captureScopeOutcome(
    capture: VisibleScopeCapture,
  ): "rejected" | "stale" | null {
    if (!capture.current()) {
      return "stale";
    }
    const latestRoute = this.#ports.readLatestRoute();
    if (latestRoute.apiUrl !== capture.scope.apiUrl) {
      return "stale";
    }
    return sameVisibleScope(latestRoute, capture.scope) ? null : "rejected";
  }

  showProjectThreadHistory(): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({ type: "show-project-threads" });
  }

  openProjectDocuments(): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({ type: "show-project-documents" });
  }

  returnToProjectList(): void {
    this.#beginIntent();
    this.#ports.transitionPresentation({ type: "return-to-projects" });
  }
}

function sameVisibleScope(
  left: VisibleWorkspaceScope,
  right: VisibleWorkspaceScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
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
