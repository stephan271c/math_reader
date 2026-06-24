"use client";

import {
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useRef,
} from "react";

import type {
  ProjectSwitcherProject,
  ProjectSwitcherRenameState,
} from "@/components/navigation/project-switcher-state";

type SubmitRenameMutation = (
  renameState: ProjectSwitcherRenameState,
) => Promise<boolean>;

export function useProjectSwitcherRenameFlow({
  activeProject,
  cancelRename,
  completeRename,
  deletePending,
  loading,
  renameState,
  setRenameName,
  startRename,
  submitRenameMutation,
}: {
  activeProject: ProjectSwitcherProject | null;
  cancelRename: () => void;
  completeRename: () => void;
  deletePending: boolean;
  loading: boolean;
  renameState: ProjectSwitcherRenameState | null;
  setRenameName: (name: string) => void;
  startRename: (project: ProjectSwitcherProject) => void;
  submitRenameMutation: SubmitRenameMutation;
}) {
  const projectNameInputRef = useRef<HTMLInputElement>(null);
  const ignoreProjectRenameBlurRef = useRef(false);

  useEffect(() => {
    if (!renameState) return;
    ignoreProjectRenameBlurRef.current = false;
    window.requestAnimationFrame(() => {
      projectNameInputRef.current?.focus();
      projectNameInputRef.current?.select();
    });
  }, [renameState?.project.id]);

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
    startRename(activeProject);
  }, [
    activeProject,
    deletePending,
    loading,
    resetRenameBlurIgnore,
    startRename,
  ]);

  const cancelRenameDraft = useCallback(() => {
    ignoreNextRenameBlur();
    cancelRename();
  }, [cancelRename, ignoreNextRenameBlur]);

  const submitRenameDraft = useCallback(
    async (draft: ProjectSwitcherRenameState) => {
      if (draft.pending) {
        resetRenameBlurIgnore();
        return;
      }

      const name = draft.name.trim();
      if (!name || name === draft.project.name) {
        cancelRenameDraft();
        return;
      }

      const renamed = await submitRenameMutation(draft);
      if (renamed) {
        ignoreNextRenameBlur();
        completeRename();
        return;
      }

      resetRenameBlurIgnore();
    },
    [
      cancelRenameDraft,
      completeRename,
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
    onNameChange: setRenameName,
    startRename: startRenameFlow,
  };
}
