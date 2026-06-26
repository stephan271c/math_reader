"use client";

import {
  type Dispatch,
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
} from "react";

import {
  normalizeProjectNameDraft,
  type ProjectSwitcherAction,
  type ProjectSwitcherProject,
  type ProjectSwitcherRenameState,
} from "@/components/navigation/project-switcher-state";

type SubmitRenameMutation = (
  renameState: ProjectSwitcherRenameState,
) => Promise<boolean>;

export function useProjectSwitcherRenameFlow({
  activeProject,
  deletePending,
  dispatch,
  loading,
  renameState,
  submitRenameMutation,
}: {
  activeProject: ProjectSwitcherProject | null;
  deletePending: boolean;
  dispatch: Dispatch<ProjectSwitcherAction>;
  loading: boolean;
  renameState: ProjectSwitcherRenameState | null;
  submitRenameMutation: SubmitRenameMutation;
}) {
  const projectNameInputRef = useRef<HTMLInputElement>(null);
  const ignoreProjectRenameBlurRef = useRef(false);
  const renameProjectId = renameState?.project.id;

  useEffect(() => {
    if (!renameProjectId) return;
    ignoreProjectRenameBlurRef.current = false;
    window.requestAnimationFrame(() => {
      projectNameInputRef.current?.focus();
      projectNameInputRef.current?.select();
    });
  }, [renameProjectId]);

  const resetRenameBlurIgnore = useCallback(() => {
    ignoreProjectRenameBlurRef.current = false;
  }, []);

  const ignoreNextRenameBlur = useCallback(() => {
    ignoreProjectRenameBlurRef.current = true;
  }, []);

  const consumeRenameBlurIgnore = useCallback(() => {
    if (ignoreProjectRenameBlurRef.current) {
      ignoreProjectRenameBlurRef.current = false;
      return true;
    }
    return false;
  }, []);

  const startRenameFlow = useCallback(() => {
    if (!activeProject || loading || deletePending) return;
    resetRenameBlurIgnore();
    dispatch({
      project: activeProject,
      type: "showRename",
    });
  }, [
    activeProject,
    deletePending,
    dispatch,
    loading,
    resetRenameBlurIgnore,
  ]);

  const cancelRenameDraft = useCallback(() => {
    ignoreNextRenameBlur();
    dispatch({ type: "cancelEditableMode" });
  }, [dispatch, ignoreNextRenameBlur]);

  const submitRenameDraft = useCallback(
    async (draft: ProjectSwitcherRenameState) => {
      if (draft.pending) {
        resetRenameBlurIgnore();
        return;
      }

      const name = normalizeProjectNameDraft(draft.name);
      if (!name || name === normalizeProjectNameDraft(draft.project.name)) {
        cancelRenameDraft();
        return;
      }

      const renamed = await submitRenameMutation(draft);
      if (renamed) {
        ignoreNextRenameBlur();
        dispatch({ type: "completeRename" });
        return;
      }

      resetRenameBlurIgnore();
    },
    [
      cancelRenameDraft,
      dispatch,
      ignoreNextRenameBlur,
      resetRenameBlurIgnore,
      submitRenameMutation,
    ],
  );

  const handleRenameSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      if (!renameState) return;
      void submitRenameDraft(renameState);
    },
    [renameState, submitRenameDraft],
  );

  const handleRenameKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      cancelRenameDraft();
    },
    [cancelRenameDraft],
  );

  const handleRenameBlur = useCallback(() => {
    if (!renameState || consumeRenameBlurIgnore()) {
      return;
    }
    void submitRenameDraft(renameState);
  }, [consumeRenameBlurIgnore, renameState, submitRenameDraft]);

  return {
    handleRenameBlur,
    handleRenameKeyDown,
    handleRenameSubmit,
    inputRef: projectNameInputRef,
    onNameChange: (name: string) => {
      dispatch({ name, type: "setRenameName" });
    },
    startRename: startRenameFlow,
  };
}
