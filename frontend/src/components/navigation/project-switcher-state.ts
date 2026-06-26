export type ProjectSwitcherProject = {
  id: string;
  name: string;
};

export type ProjectSwitcherCreateState =
  | {
      name: string;
      pending: boolean;
      source: "manual";
      type: "create";
    }
  | {
      name: string;
      pending: boolean;
      source: "required";
      type: "create";
    };

export type ProjectSwitcherState =
  | { type: "select" }
  | ProjectSwitcherCreateState
  | ProjectSwitcherRenameState
  | ProjectSwitcherDeleteState;

export type ProjectSwitcherRenameState = {
  name: string;
  pending: boolean;
  project: ProjectSwitcherProject;
  type: "rename";
};

export type ProjectSwitcherDeleteState = {
  pending: boolean;
  project: ProjectSwitcherProject;
  type: "delete";
};

export type ProjectSwitcherAction =
  | { type: "beginCreatePending" }
  | { type: "beginDeletePending" }
  | { type: "beginRenamePending" }
  | { type: "completeCreate" }
  | { type: "completeDelete"; workspaceRequiresProject: boolean }
  | { type: "completeRename" }
  | { type: "finishCreatePending" }
  | { type: "finishMutationPending" }
  | { name: string; type: "setCreateName" }
  | { name: string; type: "setRenameName" }
  | { type: "cancelEditableMode" }
  | { type: "enterManualCreate" }
  | { type: "enterRequiredCreateFromLoadedEmptyWorkspace" }
  | { type: "acceptExternalProjectArrival" }
  | { project: ProjectSwitcherProject; type: "showDelete" }
  | { project: ProjectSwitcherProject; type: "showRename" }
  | { project: ProjectSwitcherProject | null; type: "syncRenameProject" };

export const initialProjectSwitcherState: ProjectSwitcherState = {
  type: "select",
};

export function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

function requiredProjectCreationState(
  draft?: ProjectSwitcherCreateState,
): ProjectSwitcherState {
  return {
    name: draft?.name ?? "",
    pending: draft?.pending ?? false,
    source: "required",
    type: "create",
  };
}

export function initialProjectSwitcherStateForRequirement(
  required: boolean,
): ProjectSwitcherState {
  return required
    ? requiredProjectCreationState()
    : initialProjectSwitcherState;
}

export function projectDeletionLeavesWorkspaceEmpty(
  projects: ProjectSwitcherProject[],
  deletedProjectId: string,
) {
  return (
    projects.filter((project) => project.id !== deletedProjectId).length === 0
  );
}

export function projectSwitcherReducer(
  state: ProjectSwitcherState,
  action: ProjectSwitcherAction,
): ProjectSwitcherState {
  switch (action.type) {
    case "beginCreatePending":
      return state.type === "create" ? { ...state, pending: true } : state;
    case "beginDeletePending":
      return state.type === "delete" ? { ...state, pending: true } : state;
    case "beginRenamePending":
      return state.type === "rename" ? { ...state, pending: true } : state;
    case "completeCreate":
      return initialProjectSwitcherState;
    case "completeDelete":
      return action.workspaceRequiresProject
        ? requiredProjectCreationState()
        : initialProjectSwitcherState;
    case "completeRename":
      return initialProjectSwitcherState;
    case "finishCreatePending":
      return state.type === "create" ? { ...state, pending: false } : state;
    case "finishMutationPending":
      if (state.type !== "rename" && state.type !== "delete") {
        return state;
      }
      return { ...state, pending: false };
    case "setCreateName":
      return state.type === "create" ? { ...state, name: action.name } : state;
    case "setRenameName":
      return state.type === "rename" ? { ...state, name: action.name } : state;
    case "cancelEditableMode":
      return state.type === "create" && state.source === "required"
        ? state
        : initialProjectSwitcherState;
    case "enterManualCreate":
      return {
        name: "",
        pending: false,
        source: "manual",
        type: "create",
      };
    case "enterRequiredCreateFromLoadedEmptyWorkspace":
      return state.type === "select" ? requiredProjectCreationState() : state;
    case "acceptExternalProjectArrival":
      return state.type === "create" && state.source === "required"
        ? initialProjectSwitcherState
        : state;
    case "showDelete":
      return {
        pending: false,
        project: action.project,
        type: "delete",
      };
    case "showRename":
      return {
        name: action.project.name,
        pending: false,
        project: action.project,
        type: "rename",
      };
    case "syncRenameProject":
      if (state.type !== "rename") {
        return state;
      }
      if (!action.project || state.project.id !== action.project.id) {
        return initialProjectSwitcherState;
      }
      if (
        state.project.name === action.project.name &&
        state.name === action.project.name
      ) {
        return state;
      }
      return {
        ...state,
        name: action.project.name,
        project: action.project,
      };
  }
}
