"use client";

import type { ProjectRead } from "@/lib/backend-api";

import { CreateProjectInlineForm } from "./CreateProjectInlineForm";
import { DeleteProjectDialog } from "./DeleteProjectDialog";
import { ProjectSelectControl } from "./ProjectSelectControl";
import { RenameProjectInlineForm } from "./RenameProjectInlineForm";
import type { ProjectSwitcherProject } from "./types";
import { useCreateProjectDraft } from "./useCreateProjectDraft";
import { useDeleteProjectDialog } from "./useDeleteProjectDialog";
import { useRenameProjectDraft } from "./useRenameProjectDraft";

interface ProjectSwitcherProps {
  activeProject: ProjectRead | null;
  apiUrl: string;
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

export function ProjectSwitcher(props: ProjectSwitcherProps) {
  const activeProject = props.activeProject
    ? projectIdentity(props.activeProject)
    : null;
  const requiresProject = !props.loading && props.projects.length === 0;
  const createPending = props.isCreatingProject;
  const renamePending = props.isRenamingProject;
  const deletePending = props.isDeletingProject;

  const createDraft = useCreateProjectDraft({
    apiUrl: props.apiUrl,
    createAndSelectProject: props.createAndSelectProject,
    createPending,
    requiresProject,
  });
  const renameDraft = useRenameProjectDraft({
    activeProject,
    apiUrl: props.apiUrl,
    deletePending,
    loading: props.loading,
    projects: props.projects,
    renamePending,
    renameProject: props.renameProject,
  });
  const deleteDialog = useDeleteProjectDialog({
    activeProject,
    apiUrl: props.apiUrl,
    deletePending,
    deleteProject: props.deleteProject,
    projects: props.projects,
  });
  const projectControlId =
    createDraft.showingCreate || renameDraft.renamingProjectId
      ? "projectName"
      : "projectTitle";

  return (
    <>
      <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
        <label
          htmlFor={projectControlId}
          className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500"
        >
          Current Project
        </label>
        {createDraft.showingCreate ? (
          <CreateProjectInlineForm
            disabled={createPending}
            inputRef={createDraft.inputRef}
            name={createDraft.name}
            saving={createPending}
            required={requiresProject}
            onCancel={createDraft.closeDraft}
            onKeyDown={createDraft.handleKeyDown}
            onNameChange={createDraft.setName}
            onSubmit={createDraft.submit}
          />
        ) : renameDraft.renamingProject ? (
          <RenameProjectInlineForm
            disabled={renamePending}
            inputRef={renameDraft.inputRef}
            name={renameDraft.name}
            saving={renamePending}
            onBlur={renameDraft.handleBlur}
            onKeyDown={renameDraft.handleKeyDown}
            onNameChange={renameDraft.setName}
            onSubmit={renameDraft.handleSubmit}
          />
        ) : (
          <ProjectSelectControl
            activeProject={props.activeProject}
            deletePending={deletePending}
            loading={props.loading}
            projectId={props.projectId}
            projects={props.projects}
            onCreateProject={createDraft.openDraft}
            onDeleteProject={deleteDialog.startDelete}
            onRenameProject={renameDraft.startRename}
            onSelectProject={props.setProjectId}
          />
        )}
      </div>
      <DeleteProjectDialog
        deleting={deletePending}
        project={deleteDialog.pendingDeleteProject}
        onConfirm={() => void deleteDialog.confirmDelete()}
        onOpenChange={deleteDialog.handleOpenChange}
      />
    </>
  );
}
