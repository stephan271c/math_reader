import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import type { ProjectDocumentLoadEvent } from "./project-document-load";

export type ProjectOwnershipToken = Readonly<{
  projectId: string;
  revision: number;
}>;

export function projectTokensEqual(
  left: ProjectOwnershipToken | null | undefined,
  right: ProjectOwnershipToken | null | undefined,
): boolean {
  if (!left || !right) {
    return false;
  }
  return left.projectId === right.projectId && left.revision === right.revision;
}

export function projectTokenOwnsProject(
  token: ProjectOwnershipToken,
  projectId: string,
): boolean {
  return token.projectId === projectId;
}

export type ProjectDocumentListState = {
  documents: DocumentRead[];
  error: unknown | null;
  loadGeneration: number;
  projectId: string;
  projectSourceKey: string;
  status: "idle" | "loading" | "ready" | "error";
};

export type ProjectSessionState = {
  activeProjectId: string;
  projectDocuments: ProjectDocumentListState;
  projectSourceKey: string;
  projects: ProjectRead[];
  projectsLoading: boolean;
};

export const PROJECT_TRANSITION_RESET_ORDER = [
  "threadState",
  "viewerState",
  "chatState",
] as const;

export type ProjectTransitionResetOperation =
  (typeof PROJECT_TRANSITION_RESET_ORDER)[number];

export type ProjectTransitionResetContext = {
  nextProjectId: string;
  previousProjectId: string;
  projectChanged: boolean;
  projectSourceChanged: boolean;
  projectToken: ProjectOwnershipToken;
};

export type ProjectTransitionResetHandler = (
  context: ProjectTransitionResetContext,
) => void;

export type ProjectTransitionCommand =
  | {
      project: ProjectRead;
      projectSourceKey: string;
      type: "activate-project";
    }
  | {
      project: ProjectRead;
      projectSourceKey: string;
      type: "create-active-project";
    }
  | { projectId: string; projectSourceKey: string; type: "delete-project" }
  | { projectSourceKey: string; type: "project-source-loading" }
  | { projectId: string; type: "switch-project" }
  | {
      projectSourceKey: string;
      projects: ProjectRead[];
      requestedProjectId: string;
      type: "restore-from-query";
    }
  | {
      projectSourceKey: string;
      projects: ProjectRead[];
      requestedProjectId: string;
      type: "restore-from-workspace";
    };

export type ProjectTransitionOptions = {
  persistWorkspace?: boolean;
  resetScopedQuery?: boolean;
  updateUrl?: boolean;
};

export type ProjectTransitionContext = {
  forceProjectOwnershipRevision: boolean;
  nextProjectId: string;
  previousProjectId: string;
  projectChanged: boolean;
  projectSourceChanged: boolean;
};

export type ProjectTransitionEffect =
  | { type: "prune-workspace-projects"; validProjectIds: string[] }
  | { type: "remove-project-workspace"; projectId: string }
  | { type: "reset-scopes" }
  | { type: "reset-scoped-query" }
  | { type: "persist-workspace-project"; projectId: string | null }
  | { type: "update-url-project"; projectId: string }
  | { type: "refresh-documents"; projectId: string };

export type ProjectTransitionEffectPlan = {
  context: ProjectTransitionContext;
  effects: ProjectTransitionEffect[];
};

export type ProjectTransitionResult = {
  effects: ProjectTransitionEffectPlan;
  state: ProjectSessionState;
};

export type ProjectSessionAction =
  | { type: "projectsLoading" }
  | { error: unknown; projectSourceKey: string; type: "projectsLoadFailed" }
  | { project: ProjectRead; projectSourceKey: string; type: "projectRenamed" }
  | ProjectDocumentLoadEvent;

export const initialProjectSessionState: ProjectSessionState = {
  activeProjectId: "",
  projectDocuments: {
    documents: [],
    error: null,
    loadGeneration: 0,
    projectId: "",
    projectSourceKey: "",
    status: "idle",
  },
  projectSourceKey: "",
  projects: [],
  projectsLoading: true,
};

export function normalizeActiveProjectId(
  projects: ProjectRead[],
  requestedProjectId: string | null | undefined,
): string {
  if (!requestedProjectId) {
    return projects[0]?.id ?? "";
  }
  return projects.some((project) => project.id === requestedProjectId)
    ? requestedProjectId
    : (projects[0]?.id ?? "");
}

function projectDocumentStateForProject(
  projectId: string,
  projectSourceKey = "",
): ProjectDocumentListState {
  return {
    documents: [],
    error: null,
    loadGeneration: 0,
    projectId,
    projectSourceKey,
    status: projectId ? "idle" : "ready",
  };
}

function applyActiveProjectId(
  state: ProjectSessionState,
  activeProjectId: string,
  options: { resetDocuments?: boolean } = {},
): ProjectSessionState {
  const shouldResetDocuments =
    options.resetDocuments || state.activeProjectId !== activeProjectId;
  if (state.activeProjectId === activeProjectId && !shouldResetDocuments) {
    return state;
  }
  return {
    ...state,
    activeProjectId,
    projectDocuments: shouldResetDocuments
      ? projectDocumentStateForProject(activeProjectId, state.projectSourceKey)
      : state.projectDocuments,
  };
}

function transitionStateForCommand(
  state: ProjectSessionState,
  command: ProjectTransitionCommand,
): ProjectSessionState {
  switch (command.type) {
    case "activate-project": {
      const projects = [
        command.project,
        ...state.projects.filter((item) => item.id !== command.project.id),
      ];
      return applyActiveProjectId({ ...state, projects }, command.project.id);
    }
    case "create-active-project": {
      const projects = [
        command.project,
        ...state.projects.filter((item) => item.id !== command.project.id),
      ];
      return {
        ...state,
        activeProjectId: command.project.id,
        projectDocuments: projectDocumentStateForProject(
          command.project.id,
          state.projectSourceKey,
        ),
        projects,
      };
    }
    case "delete-project": {
      const projects = state.projects.filter(
        (project) => project.id !== command.projectId,
      );
      const requestedActiveProjectId =
        state.activeProjectId === command.projectId
          ? (projects[0]?.id ?? "")
          : state.activeProjectId;
      return applyActiveProjectId(
        { ...state, projects },
        normalizeActiveProjectId(projects, requestedActiveProjectId),
      );
    }
    case "project-source-loading": {
      const projectSourceChanged =
        state.projectSourceKey !== command.projectSourceKey;
      return {
        ...state,
        projectDocuments: projectSourceChanged
          ? projectDocumentStateForProject(
              state.activeProjectId,
              command.projectSourceKey,
            )
          : state.projectDocuments,
        projectSourceKey: command.projectSourceKey,
        projectsLoading: true,
      };
    }
    case "restore-from-query":
    case "restore-from-workspace": {
      const projectSourceChanged =
        state.projectSourceKey !== command.projectSourceKey;
      const nextState = {
        ...state,
        projectSourceKey: command.projectSourceKey,
        projects: command.projects,
        projectsLoading: false,
      };
      return applyActiveProjectId(
        nextState,
        normalizeActiveProjectId(command.projects, command.requestedProjectId),
        { resetDocuments: projectSourceChanged },
      );
    }
    case "switch-project":
      return applyActiveProjectId(
        state,
        normalizeActiveProjectId(state.projects, command.projectId),
      );
  }
}

function staleProjectSourceOwnedCommand(
  state: ProjectSessionState,
  command: ProjectTransitionCommand,
): boolean {
  if (command.type === "project-source-loading") {
    return false;
  }
  if (!("projectSourceKey" in command) || !state.projectSourceKey) {
    return false;
  }
  return state.projectSourceKey !== command.projectSourceKey;
}

function noopProjectTransitionResult(
  state: ProjectSessionState,
): ProjectTransitionResult {
  return {
    effects: {
      context: {
        forceProjectOwnershipRevision: false,
        nextProjectId: state.activeProjectId,
        previousProjectId: state.activeProjectId,
        projectChanged: false,
        projectSourceChanged: false,
      },
      effects: [],
    },
    state,
  };
}

function projectDocumentLoadMatches(
  state: ProjectSessionState,
  action: ProjectDocumentLoadEvent,
): boolean {
  return (
    state.projectDocuments.projectId === action.projectId &&
    state.projectDocuments.projectSourceKey === action.projectSourceKey &&
    state.projectDocuments.loadGeneration === action.loadGeneration
  );
}

export function planProjectTransition(
  state: ProjectSessionState,
  command: ProjectTransitionCommand,
  options: ProjectTransitionOptions = {},
): ProjectTransitionResult {
  if (staleProjectSourceOwnedCommand(state, command)) {
    return noopProjectTransitionResult(state);
  }

  const nextState = transitionStateForCommand(state, command);
  const projectChanged = state.activeProjectId !== nextState.activeProjectId;
  const projectSourceChanged =
    (command.type === "project-source-loading" ||
      command.type === "restore-from-query" ||
      command.type === "restore-from-workspace") &&
    state.projectSourceKey !== command.projectSourceKey;
  const projectContextChanged =
    projectChanged ||
    (projectSourceChanged &&
      Boolean(state.activeProjectId || nextState.activeProjectId));
  const sourceReloadAfterHydration =
    projectSourceChanged &&
    Boolean(state.projectSourceKey) &&
    Boolean(nextState.activeProjectId);
  const resetScopedQuery =
    (projectChanged && Boolean(options.resetScopedQuery)) ||
    sourceReloadAfterHydration;
  const removeWorkspaceProjectIds =
    command.type === "delete-project" ? [command.projectId] : [];
  const validWorkspaceProjectIds =
    command.type === "restore-from-query" ||
    command.type === "restore-from-workspace"
      ? command.projects.map((project) => project.id)
      : null;
  const persistWorkspace =
    command.type === "project-source-loading"
      ? false
      : (options.persistWorkspace ?? true);
  const updateUrl =
    Boolean(options.updateUrl) &&
    (command.type !== "delete-project" || projectChanged);
  const refreshDocuments =
    Boolean(nextState.activeProjectId) && projectContextChanged;
  const effects: ProjectTransitionEffect[] = [];

  if (validWorkspaceProjectIds) {
    effects.push({
      type: "prune-workspace-projects",
      validProjectIds: validWorkspaceProjectIds,
    });
  }
  for (const projectId of removeWorkspaceProjectIds) {
    effects.push({ type: "remove-project-workspace", projectId });
  }
  if (projectContextChanged) {
    effects.push({ type: "reset-scopes" });
  }
  if (resetScopedQuery) {
    effects.push({ type: "reset-scoped-query" });
  }
  if (persistWorkspace) {
    effects.push({
      type: "persist-workspace-project",
      projectId: nextState.activeProjectId || null,
    });
  }
  if (updateUrl) {
    effects.push({
      type: "update-url-project",
      projectId: nextState.activeProjectId,
    });
  }
  if (refreshDocuments) {
    effects.push({
      type: "refresh-documents",
      projectId: nextState.activeProjectId,
    });
  }

  return {
    effects: {
      context: {
        forceProjectOwnershipRevision: projectContextChanged,
        nextProjectId: nextState.activeProjectId,
        previousProjectId: state.activeProjectId,
        projectChanged,
        projectSourceChanged,
      },
      effects,
    },
    state: nextState,
  };
}

export function projectSessionReducer(
  state: ProjectSessionState,
  action: ProjectSessionAction,
): ProjectSessionState {
  switch (action.type) {
    case "projectsLoading":
      return { ...state, projectsLoading: true };
    case "projectsLoadFailed":
      if (state.projectSourceKey !== action.projectSourceKey) {
        return state;
      }
      return { ...state, projectsLoading: false };
    case "projectRenamed":
      if (state.projectSourceKey !== action.projectSourceKey) {
        return state;
      }
      return {
        ...state,
        projects: state.projects.map((item) =>
          item.id === action.project.id ? action.project : item,
        ),
      };
    case "documentsLoading":
      if (
        state.activeProjectId !== action.projectId ||
        state.projectSourceKey !== action.projectSourceKey
      ) {
        return state;
      }
      return {
        ...state,
        projectDocuments: {
          documents: [],
          error: null,
          loadGeneration: action.loadGeneration,
          projectId: action.projectId,
          projectSourceKey: action.projectSourceKey,
          status: "loading",
        },
      };
    case "documentsRefreshStarted":
      if (
        state.activeProjectId !== action.projectId ||
        state.projectSourceKey !== action.projectSourceKey
      ) {
        return state;
      }
      return {
        ...state,
        projectDocuments: {
          ...state.projectDocuments,
          loadGeneration: action.loadGeneration,
          projectId: action.projectId,
          projectSourceKey: action.projectSourceKey,
        },
      };
    case "documentsLoaded":
      if (!projectDocumentLoadMatches(state, action)) {
        return state;
      }
      return {
        ...state,
        projectDocuments: {
          documents: action.documents,
          error: null,
          loadGeneration: action.loadGeneration,
          projectId: action.projectId,
          projectSourceKey: action.projectSourceKey,
          status: "ready",
        },
      };
    case "documentsLoadFailed":
      if (!projectDocumentLoadMatches(state, action)) {
        return state;
      }
      return {
        ...state,
        projectDocuments: {
          documents: [],
          error: action.error,
          loadGeneration: action.loadGeneration,
          projectId: action.projectId,
          projectSourceKey: action.projectSourceKey,
          status: "error",
        },
      };
    case "documentsRefreshFailed":
      if (!projectDocumentLoadMatches(state, action)) {
        return state;
      }
      return state;
  }
}
