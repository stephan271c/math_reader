"use client";

import { useCallback, useMemo, useReducer } from "react";

import {
  initialProjectSwitcherStateForRequirement,
  projectSwitcherReducer,
  type ProjectSwitcherProject,
} from "@/components/navigation/project-switcher-state";

type ProjectSwitcherWorkspaceRequirementActions = {
  acceptExternalProjectArrival: () => void;
  enterRequiredCreateFromLoadedEmptyWorkspace: () => void;
};

type ProjectSwitcherCreateActions = {
  cancelEditableMode: () => void;
  enterManualCreate: () => void;
  setCreateName: (name: string) => void;
};

type ProjectSwitcherCreateMutationActions = {
  submitCreateFailed: () => void;
  submitCreateStarted: () => void;
  submitCreateSucceeded: () => void;
};

type ProjectSwitcherRenameActions = {
  cancelEditableMode: () => void;
  setRenameName: (name: string) => void;
  startRename: (project: ProjectSwitcherProject) => void;
  submitRenameSucceeded: () => void;
  syncRenameProject: (project: ProjectSwitcherProject | null) => void;
};

type ProjectSwitcherRenameMutationActions = {
  submitRenameFailed: () => void;
  submitRenameStarted: () => void;
};

type ProjectSwitcherDeleteActions = {
  cancelEditableMode: () => void;
  startDelete: (project: ProjectSwitcherProject) => void;
};

type ProjectSwitcherDeleteMutationActions = {
  confirmDeleteFailed: () => void;
  confirmDeleteStarted: () => void;
  confirmDeleteSucceeded: (workspaceRequiresProject: boolean) => void;
};

export function useProjectSwitcherModeController(
  workspaceRequiresInitialProject: boolean,
) {
  const [state, dispatch] = useReducer(
    projectSwitcherReducer,
    workspaceRequiresInitialProject,
    initialProjectSwitcherStateForRequirement,
  );

  const acceptExternalProjectArrival = useCallback(() => {
    dispatch({ type: "acceptExternalProjectArrival" });
  }, []);

  const cancelEditableMode = useCallback(() => {
    dispatch({ type: "cancelEditableMode" });
  }, []);

  const confirmDeleteFailed = useCallback(() => {
    dispatch({ type: "finishMutationPending" });
  }, []);

  const confirmDeleteStarted = useCallback(() => {
    dispatch({ type: "beginDeletePending" });
  }, []);

  const confirmDeleteSucceeded = useCallback(
    (workspaceRequiresProject: boolean) => {
      dispatch({
        type: "completeDelete",
        workspaceRequiresProject,
      });
    },
    [],
  );

  const enterManualCreate = useCallback(() => {
    dispatch({ type: "enterManualCreate" });
  }, []);

  const enterRequiredCreateFromLoadedEmptyWorkspace = useCallback(() => {
    dispatch({ type: "enterRequiredCreateFromLoadedEmptyWorkspace" });
  }, []);

  const setCreateName = useCallback((name: string) => {
    dispatch({ name, type: "setCreateName" });
  }, []);

  const setRenameName = useCallback((name: string) => {
    dispatch({ name, type: "setRenameName" });
  }, []);

  const startDelete = useCallback((project: ProjectSwitcherProject) => {
    dispatch({
      project,
      type: "showDelete",
    });
  }, []);

  const startRename = useCallback((project: ProjectSwitcherProject) => {
    dispatch({
      project,
      type: "showRename",
    });
  }, []);

  const submitCreateFailed = useCallback(() => {
    dispatch({ type: "finishCreatePending" });
  }, []);

  const submitCreateStarted = useCallback(() => {
    dispatch({ type: "beginCreatePending" });
  }, []);

  const submitCreateSucceeded = useCallback(() => {
    dispatch({ type: "completeCreate" });
  }, []);

  const submitRenameFailed = useCallback(() => {
    dispatch({ type: "finishMutationPending" });
  }, []);

  const submitRenameStarted = useCallback(() => {
    dispatch({ type: "beginRenamePending" });
  }, []);

  const submitRenameSucceeded = useCallback(() => {
    dispatch({ type: "completeRename" });
  }, []);

  const syncRenameProject = useCallback(
    (project: ProjectSwitcherProject | null) => {
      dispatch({
        project,
        type: "syncRenameProject",
      });
    },
    [],
  );

  const workspaceRequirementActions =
    useMemo<ProjectSwitcherWorkspaceRequirementActions>(
      () => ({
        acceptExternalProjectArrival,
        enterRequiredCreateFromLoadedEmptyWorkspace,
      }),
      [
        acceptExternalProjectArrival,
        enterRequiredCreateFromLoadedEmptyWorkspace,
      ],
    );

  const createActions = useMemo<ProjectSwitcherCreateActions>(
    () => ({
      cancelEditableMode,
      enterManualCreate,
      setCreateName,
    }),
    [cancelEditableMode, enterManualCreate, setCreateName],
  );

  const createMutationActions = useMemo<ProjectSwitcherCreateMutationActions>(
    () => ({
      submitCreateFailed,
      submitCreateStarted,
      submitCreateSucceeded,
    }),
    [submitCreateFailed, submitCreateStarted, submitCreateSucceeded],
  );

  const renameActions = useMemo<ProjectSwitcherRenameActions>(
    () => ({
      cancelEditableMode,
      setRenameName,
      startRename,
      submitRenameSucceeded,
      syncRenameProject,
    }),
    [
      cancelEditableMode,
      setRenameName,
      startRename,
      submitRenameSucceeded,
      syncRenameProject,
    ],
  );

  const renameMutationActions = useMemo<ProjectSwitcherRenameMutationActions>(
    () => ({
      submitRenameFailed,
      submitRenameStarted,
    }),
    [submitRenameFailed, submitRenameStarted],
  );

  const deleteActions = useMemo<ProjectSwitcherDeleteActions>(
    () => ({
      cancelEditableMode,
      startDelete,
    }),
    [cancelEditableMode, startDelete],
  );

  const deleteMutationActions = useMemo<ProjectSwitcherDeleteMutationActions>(
    () => ({
      confirmDeleteFailed,
      confirmDeleteStarted,
      confirmDeleteSucceeded,
    }),
    [confirmDeleteFailed, confirmDeleteStarted, confirmDeleteSucceeded],
  );

  return {
    createActions,
    createMutationActions,
    deleteActions,
    deleteMutationActions,
    renameActions,
    renameMutationActions,
    state,
    workspaceRequirementActions,
  };
}
