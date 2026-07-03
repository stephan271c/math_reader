"use client";

import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

import type { ProjectSwitcherProject } from "./DeleteProjectDialog";

interface UseDeleteProjectDialogOptions {
  activeProject: ProjectSwitcherProject | null;
  apiUrl: string;
  deletePending: boolean;
  deleteProject: (projectId: string) => Promise<void>;
  projects: ProjectRead[];
}

export function useDeleteProjectDialog({
  activeProject,
  apiUrl,
  deletePending,
  deleteProject,
  projects,
}: UseDeleteProjectDialogOptions) {
  const submittedDeleteRef = useRef<{
    apiUrl: string;
    projectId: string;
  } | null>(null);
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectSwitcherProject | null>(null);

  useEffect(() => {
    submittedDeleteRef.current = null;
    setPendingDeleteProject(null);
  }, [apiUrl]);

  useEffect(() => {
    if (!pendingDeleteProject) return;
    if (projects.some((project) => project.id === pendingDeleteProject.id)) {
      return;
    }
    setPendingDeleteProject(null);
  }, [pendingDeleteProject, projects]);

  const startDelete = () => {
    if (!activeProject) return;
    setPendingDeleteProject(activeProject);
  };

  const confirmDelete = async () => {
    if (!pendingDeleteProject || deletePending) return;
    const targetProject = pendingDeleteProject;
    const action = {
      apiUrl,
      projectId: targetProject.id,
    };
    submittedDeleteRef.current = action;
    try {
      await deleteProject(targetProject.id);
      if (submittedDeleteRef.current !== action) return;
      submittedDeleteRef.current = null;
      setPendingDeleteProject(null);
      toast.success("Project deleted", {
        description: "The project and its project threads were removed.",
      });
    } catch (error) {
      if (submittedDeleteRef.current !== action) return;
      submittedDeleteRef.current = null;
      logApiError("Failed to delete project", error);
      const message =
        error instanceof Error ? error.message : "Project deletion failed.";
      toast.error("Could not delete project", {
        description: message,
      });
    }
  };

  const handleOpenChange = (open: boolean) => {
    if (!open && pendingDeleteProject && !deletePending) {
      setPendingDeleteProject(null);
      if (submittedDeleteRef.current?.projectId === pendingDeleteProject.id) {
        submittedDeleteRef.current = null;
      }
    }
  };

  return {
    confirmDelete,
    handleOpenChange,
    pendingDeleteProject,
    startDelete,
  };
}
