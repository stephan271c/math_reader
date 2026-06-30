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

import { CreateProjectInlineForm } from "./CreateProjectInlineForm";
import {
  DeleteProjectDialog,
  type ProjectSwitcherProject,
} from "./DeleteProjectDialog";
import { ProjectSelectControl } from "./ProjectSelectControl";
import { RenameProjectInlineForm } from "./RenameProjectInlineForm";

interface ProjectSwitcherProps {
  activeProject: ProjectRead | null;
  createAndSelectProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
  loading: boolean;
  projectId: string;
  projects: ProjectRead[];
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  setProjectId: (projectId: string) => void;
}

function projectIdentity(project: ProjectRead): ProjectSwitcherProject {
  return { id: project.id, name: project.name };
}

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function ProjectSwitcher(props: ProjectSwitcherProps) {
  const mountedRef = useRef(true);
  const createInputRef = useRef<HTMLInputElement>(null);
  const renameInputRef = useRef<HTMLInputElement>(null);
  const ignoreProjectRenameBlurRef = useRef(false);
  const [createDraftOpen, setCreateDraftOpen] = useState(false);
  const [createName, setCreateName] = useState("");
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(
    null,
  );
  const [renameName, setRenameName] = useState("");
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectSwitcherProject | null>(null);

  const activeProject = props.activeProject
    ? projectIdentity(props.activeProject)
    : null;
  const activeProjectId = activeProject?.id;
  const renamingProject = renamingProjectId
    ? (props.projects.find((project) => project.id === renamingProjectId) ??
      (props.activeProject?.id === renamingProjectId
        ? props.activeProject
        : null))
    : null;
  const renamingProjectExists = !!renamingProject;
  const requiresProject = !props.loading && props.projects.length === 0;
  const showingCreate = requiresProject || createDraftOpen;
  const createPending = props.isCreatingProject;
  const renamePending = props.isRenamingProject;
  const deletePending = props.isDeletingProject;
  const projectControlId =
    showingCreate || renamingProjectId ? "projectName" : "projectTitle";

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!showingCreate) return;
    createInputRef.current?.focus();
  }, [showingCreate]);

  useEffect(() => {
    if (!renamingProjectId) return;
    const animationFrame = window.requestAnimationFrame(() => {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [renamingProjectId]);

  useEffect(() => {
    if (!renamingProjectId) return;
    if (!renamingProjectExists || activeProjectId !== renamingProjectId) {
      ignoreProjectRenameBlurRef.current = true;
      setRenamingProjectId(null);
      setRenameName("");
    }
  }, [activeProjectId, renamingProjectExists, renamingProjectId]);

  useEffect(() => {
    if (requiresProject || createDraftOpen) return;
    setCreateName("");
  }, [createDraftOpen, requiresProject]);

  const closeCreateDraft = () => {
    setCreateDraftOpen(false);
    setCreateName("");
  };

  const cancelRenameDraft = () => {
    ignoreProjectRenameBlurRef.current = true;
    setRenamingProjectId(null);
    setRenameName("");
  };

  const submitCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = normalizeProjectNameDraft(createName);
    if (!name || createPending) return;

    try {
      await props.createAndSelectProject(name);
      if (!mountedRef.current) return;
      closeCreateDraft();
    } catch (error) {
      if (!mountedRef.current) return;
      logApiError("Failed to create project", error);
      const message =
        error instanceof Error ? error.message : "Project creation failed.";
      toast.error("Could not create project", {
        description: message,
      });
    }
  };

  const handleCreateKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape" || requiresProject) {
      return;
    }
    event.preventDefault();
    closeCreateDraft();
  };

  const startRename = () => {
    if (!activeProject || props.loading || deletePending) return;
    ignoreProjectRenameBlurRef.current = false;
    setRenamingProjectId(activeProject.id);
    setRenameName(activeProject.name);
  };

  const submitRenameDraft = async () => {
    if (!renamingProjectId || renamePending) {
      ignoreProjectRenameBlurRef.current = false;
      return;
    }
    if (!renamingProject) {
      cancelRenameDraft();
      return;
    }

    const name = normalizeProjectNameDraft(renameName);
    if (!name || name === normalizeProjectNameDraft(renamingProject.name)) {
      cancelRenameDraft();
      return;
    }

    try {
      await props.renameProject(renamingProjectId, name);
      if (!mountedRef.current) return;
      cancelRenameDraft();
    } catch (error) {
      if (!mountedRef.current) return;
      logApiError("Failed to rename project", error);
      const message =
        error instanceof Error ? error.message : "Project rename failed.";
      toast.error("Could not rename project", {
        description: message,
      });
      ignoreProjectRenameBlurRef.current = false;
    }
  };

  const handleRenameSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitRenameDraft();
  };

  const handleRenameKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    cancelRenameDraft();
  };

  const handleRenameBlur = () => {
    if (ignoreProjectRenameBlurRef.current) {
      ignoreProjectRenameBlurRef.current = false;
      return;
    }
    void submitRenameDraft();
  };

  const startDelete = () => {
    if (!activeProject) return;
    setPendingDeleteProject(activeProject);
  };

  const confirmDelete = async () => {
    if (!pendingDeleteProject || deletePending) return;
    const targetProject = pendingDeleteProject;
    try {
      await props.deleteProject(targetProject.id);
      if (!mountedRef.current) return;
      setPendingDeleteProject(null);
      toast.success("Project deleted", {
        description: "The project and its project threads were removed.",
      });
    } catch (error) {
      if (!mountedRef.current) return;
      logApiError("Failed to delete project", error);
      const message =
        error instanceof Error ? error.message : "Project deletion failed.";
      toast.error("Could not delete project", {
        description: message,
      });
    }
  };

  const handleDeleteOpenChange = (open: boolean) => {
    if (!open && pendingDeleteProject && !deletePending) {
      setPendingDeleteProject(null);
    }
  };

  return (
    <>
      <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
        <label
          htmlFor={projectControlId}
          className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500"
        >
          Current Project
        </label>
        {showingCreate ? (
          <CreateProjectInlineForm
            disabled={createPending}
            inputRef={createInputRef}
            name={createName}
            saving={createPending}
            required={requiresProject}
            onCancel={closeCreateDraft}
            onKeyDown={handleCreateKeyDown}
            onNameChange={setCreateName}
            onSubmit={submitCreate}
          />
        ) : renamingProject ? (
          <RenameProjectInlineForm
            disabled={renamePending}
            inputRef={renameInputRef}
            name={renameName}
            saving={renamePending}
            onBlur={handleRenameBlur}
            onKeyDown={handleRenameKeyDown}
            onNameChange={setRenameName}
            onSubmit={handleRenameSubmit}
          />
        ) : (
          <ProjectSelectControl
            activeProject={props.activeProject}
            deletePending={deletePending}
            loading={props.loading}
            projectId={props.projectId}
            projects={props.projects}
            onCreateProject={() => setCreateDraftOpen(true)}
            onDeleteProject={startDelete}
            onRenameProject={startRename}
            onSelectProject={props.setProjectId}
          />
        )}
      </div>
      <DeleteProjectDialog
        deleting={deletePending}
        project={pendingDeleteProject}
        onConfirm={() => void confirmDelete()}
        onOpenChange={handleDeleteOpenChange}
      />
    </>
  );
}
