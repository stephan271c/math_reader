"use client";

import {
  type FormEvent,
  type KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

import type { ProjectSwitcherProject } from "./DeleteProjectDialog";

interface UseRenameProjectDraftOptions {
  activeProject: ProjectSwitcherProject | null;
  apiUrl: string;
  deletePending: boolean;
  loading: boolean;
  projects: ProjectRead[];
  renamePending: boolean;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
}

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function useRenameProjectDraft({
  activeProject,
  apiUrl,
  deletePending,
  loading,
  projects,
  renamePending,
  renameProject,
}: UseRenameProjectDraftOptions) {
  const inputRef = useRef<HTMLInputElement>(null);
  const ignoreBlurRef = useRef(false);
  const submittedRenameRef = useRef<{
    apiUrl: string;
    projectId: string;
  } | null>(null);
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(
    null,
  );
  const [name, setName] = useState("");

  const renamingProject = renamingProjectId
    ? (projects.find((project) => project.id === renamingProjectId) ??
      (activeProject?.id === renamingProjectId ? activeProject : null))
    : null;
  const activeProjectId = activeProject?.id;

  useEffect(() => {
    ignoreBlurRef.current = true;
    submittedRenameRef.current = null;
    setRenamingProjectId(null);
    setName("");
  }, [apiUrl]);

  useEffect(() => {
    if (!renamingProjectId) return;
    const animationFrame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [renamingProjectId]);

  const cancelDraft = () => {
    ignoreBlurRef.current = true;
    if (submittedRenameRef.current?.projectId === renamingProjectId) {
      submittedRenameRef.current = null;
    }
    setRenamingProjectId(null);
    setName("");
  };

  useEffect(() => {
    if (!renamingProjectId) return;
    if (!renamingProject || activeProjectId !== renamingProjectId) {
      cancelDraft();
    }
  }, [activeProjectId, renamingProject, renamingProjectId]);

  const startRename = () => {
    if (!activeProject || loading || deletePending) return;
    ignoreBlurRef.current = false;
    setRenamingProjectId(activeProject.id);
    setName(activeProject.name);
  };

  const submitDraft = async () => {
    if (!renamingProjectId || renamePending) {
      ignoreBlurRef.current = false;
      return;
    }
    if (!renamingProject) {
      cancelDraft();
      return;
    }

    const projectName = normalizeProjectNameDraft(name);
    if (
      !projectName ||
      projectName === normalizeProjectNameDraft(renamingProject.name)
    ) {
      cancelDraft();
      return;
    }

    const action = {
      apiUrl,
      projectId: renamingProjectId,
    };
    submittedRenameRef.current = action;
    try {
      await renameProject(renamingProjectId, projectName);
      if (submittedRenameRef.current !== action) return;
      submittedRenameRef.current = null;
      cancelDraft();
    } catch (error) {
      if (submittedRenameRef.current !== action) return;
      submittedRenameRef.current = null;
      logApiError("Failed to rename project", error);
      const message =
        error instanceof Error ? error.message : "Project rename failed.";
      toast.error("Could not rename project", {
        description: message,
      });
      ignoreBlurRef.current = false;
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitDraft();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    cancelDraft();
  };

  const handleBlur = () => {
    if (ignoreBlurRef.current) {
      ignoreBlurRef.current = false;
      return;
    }
    void submitDraft();
  };

  return {
    handleBlur,
    handleKeyDown,
    handleSubmit,
    inputRef,
    name,
    renamingProject,
    renamingProjectId,
    setName,
    startRename,
  };
}
