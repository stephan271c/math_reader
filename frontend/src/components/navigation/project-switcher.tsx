"use client";

import {
  type Dispatch,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
  useCallback,
  useEffect,
  useReducer,
  useRef,
} from "react";
import { Check, ChevronDown, Loader2, Plus, Trash2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  useProjectSwitcherCreateMutation,
  useProjectSwitcherDeleteMutation,
  useProjectSwitcherRenameMutation,
} from "@/components/navigation/project-switcher-mutations";
import { useProjectSwitcherRenameFlow } from "@/components/navigation/project-switcher-rename-flow";
import {
  initialProjectSwitcherStateForRequirement,
  normalizeProjectNameDraft,
  projectSwitcherReducer,
  type ProjectSwitcherAction,
  type ProjectSwitcherProject,
} from "@/components/navigation/project-switcher-state";
import { useProjectSwitcherWorkspaceRequirement } from "@/components/navigation/project-switcher-workspace-requirement";
import type { ProjectRead } from "@/lib/backend-api";
import { cn } from "@/lib/utils";

interface ProjectSwitcherProps {
  activeProject: ProjectRead | null;
  createProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  loading: boolean;
  projectId: string;
  projects: ProjectRead[];
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  setProjectId: (projectId: string) => void;
}

function projectIdentity(project: ProjectRead): ProjectSwitcherProject {
  return { id: project.id, name: project.name };
}

function useProjectSwitcherRenameProjectSync({
  activeProjectId,
  activeProjectName,
  dispatch,
  renameProjectId,
}: {
  activeProjectId: string | undefined;
  activeProjectName: string | undefined;
  dispatch: Dispatch<ProjectSwitcherAction>;
  renameProjectId: string | undefined;
}) {
  useEffect(() => {
    if (!renameProjectId) return;
    dispatch({
      project:
        activeProjectId && activeProjectName !== undefined
          ? { id: activeProjectId, name: activeProjectName }
          : null,
      type: "syncRenameProject",
    });
  }, [activeProjectId, activeProjectName, dispatch, renameProjectId]);
}

type CreateProjectSource = "manual" | "required";

export function ProjectSwitcher(props: ProjectSwitcherProps) {
  const workspaceRequiresInitialProject =
    !props.loading && props.projects.length === 0;
  const [state, dispatch] = useReducer(
    projectSwitcherReducer,
    workspaceRequiresInitialProject,
    initialProjectSwitcherStateForRequirement,
  );
  const createInputRef = useRef<HTMLInputElement>(null);
  const acceptExternalProjectArrival = useCallback(() => {
    dispatch({ type: "acceptExternalProjectArrival" });
  }, [dispatch]);
  const enterRequiredCreateFromLoadedEmptyWorkspace = useCallback(() => {
    dispatch({ type: "enterRequiredCreateFromLoadedEmptyWorkspace" });
  }, [dispatch]);

  const activeProject = props.activeProject
    ? projectIdentity(props.activeProject)
    : null;
  const createState = state.type === "create" ? state : null;
  const isCreateMode = !!createState;
  const renameState = state.type === "rename" ? state : null;
  const deleteState = state.type === "delete" ? state : null;
  const deletePending = deleteState?.pending ?? false;
  const projectControlId =
    createState || renameState
      ? "projectName"
      : "projectTitle";

  useProjectSwitcherWorkspaceRequirement({
    acceptExternalProjectArrival,
    enterRequiredCreateFromLoadedEmptyWorkspace,
    loading: props.loading,
    projectCount: props.projects.length,
  });

  const submitCreateMutation = useProjectSwitcherCreateMutation({
    createProject: props.createProject,
    dispatch,
  });
  const submitRenameMutation = useProjectSwitcherRenameMutation({
    dispatch,
    renameProject: props.renameProject,
  });
  const confirmDeleteMutation = useProjectSwitcherDeleteMutation({
    deleteProject: props.deleteProject,
    dispatch,
    projects: props.projects,
  });

  useEffect(() => {
    if (!isCreateMode) return;
    createInputRef.current?.focus();
  }, [isCreateMode]);

  useProjectSwitcherRenameProjectSync({
    activeProjectId: activeProject?.id,
    activeProjectName: activeProject?.name,
    dispatch,
    renameProjectId: renameState?.project.id,
  });
  const renameFlow = useProjectSwitcherRenameFlow({
    activeProject,
    deletePending,
    dispatch,
    loading: props.loading,
    renameState,
    submitRenameMutation,
  });

  const submitCreate = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!createState) return;
    void submitCreateMutation(createState);
  };

  const handleCreateKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape" || createState?.source !== "manual") {
      return;
    }
    event.preventDefault();
    dispatch({ type: "cancelEditableMode" });
  };

  const startDelete = () => {
    if (!activeProject) return;
    dispatch({
      project: activeProject,
      type: "showDelete",
    });
  };

  const confirmDelete = () => {
    if (!deleteState) return;
    void confirmDeleteMutation(deleteState);
  };

  const handleDeleteOpenChange = (open: boolean) => {
    if (!open && deleteState && !deleteState.pending) {
      dispatch({ type: "cancelEditableMode" });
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
        {createState ? (
          <CreateProjectForm
            disabled={createState.pending}
            inputRef={createInputRef}
            name={createState.name}
            saving={createState.pending}
            source={createState.source}
            onCancel={() => dispatch({ type: "cancelEditableMode" })}
            onKeyDown={handleCreateKeyDown}
            onNameChange={(name) => dispatch({ name, type: "setCreateName" })}
            onSubmit={submitCreate}
          />
        ) : renameState ? (
          <RenameProjectForm
            disabled={renameState.pending}
            inputRef={renameFlow.inputRef}
            name={renameState.name}
            saving={renameState.pending}
            onBlur={renameFlow.handleRenameBlur}
            onKeyDown={renameFlow.handleRenameKeyDown}
            onNameChange={renameFlow.onNameChange}
            onSubmit={renameFlow.handleRenameSubmit}
          />
        ) : (
          <ProjectSelectView
            activeProject={props.activeProject}
            deletePending={deletePending}
            loading={props.loading}
            projectId={props.projectId}
            projects={props.projects}
            onCreateProject={() => dispatch({ type: "enterManualCreate" })}
            onDeleteProject={startDelete}
            onRenameProject={renameFlow.startRename}
            onSelectProject={props.setProjectId}
          />
        )}
      </div>
      <ProjectDeleteDialog
        deleting={deletePending}
        project={deleteState?.project ?? null}
        onConfirm={confirmDelete}
        onOpenChange={handleDeleteOpenChange}
      />
    </>
  );
}

function CreateProjectForm({
  disabled,
  inputRef,
  name,
  saving,
  source,
  onCancel,
  onKeyDown,
  onNameChange,
  onSubmit,
}: {
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  saving: boolean;
  source: CreateProjectSource;
  onCancel: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}) {
  return (
    <form className="mt-2 flex items-center gap-2" onSubmit={onSubmit}>
      <ProjectNameFields
        disabled={disabled}
        inputRef={inputRef}
        name={name}
        onKeyDown={onKeyDown}
        onNameChange={onNameChange}
      />
      <Button
        type="submit"
        size="icon"
        className="h-11 w-11 shrink-0 bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
        disabled={!normalizeProjectNameDraft(name) || disabled}
        title="Create project"
      >
        {saving ? (
          <Loader2 className="size-4 animate-spin" />
        ) : (
          <Check className="size-4" />
        )}
      </Button>
      {source === "manual" && (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="h-11 w-11 shrink-0"
          disabled={disabled}
          onClick={onCancel}
          title="Cancel"
        >
          <X className="size-4" />
        </Button>
      )}
    </form>
  );
}

function ProjectSelectView({
  activeProject,
  deletePending,
  loading,
  projectId,
  projects,
  onCreateProject,
  onDeleteProject,
  onRenameProject,
  onSelectProject,
}: {
  activeProject: ProjectRead | null;
  deletePending: boolean;
  loading: boolean;
  projectId: string;
  projects: ProjectRead[];
  onCreateProject: () => void;
  onDeleteProject: () => void;
  onRenameProject: () => void;
  onSelectProject: (projectId: string) => void;
}) {
  return (
    <div className="mt-2 flex items-center gap-2">
      <div
        className={cn(
          "flex h-11 min-w-0 flex-1 overflow-hidden rounded-xl border border-slate-300 bg-white shadow-xs transition-colors",
          loading || deletePending
            ? "opacity-50"
            : "hover:border-slate-400 has-[button:focus-visible]:border-ring has-[button:focus-visible]:ring-ring/50 has-[button:focus-visible]:ring-[3px] has-[select:focus-visible]:border-ring has-[select:focus-visible]:ring-ring/50 has-[select:focus-visible]:ring-[3px]",
        )}
      >
        <button
          id="projectTitle"
          type="button"
          className="flex min-w-0 flex-1 items-center px-3 text-left text-sm font-medium text-slate-900 transition-colors hover:bg-slate-50 focus-visible:outline-none disabled:pointer-events-none"
          onClick={onRenameProject}
          disabled={loading || deletePending || !activeProject}
          title="Rename project"
          aria-label={
            activeProject
              ? `Rename project ${activeProject.name}`
              : "Rename project"
          }
        >
          <span className="truncate">
            {activeProject?.name ?? "Select a project"}
          </span>
        </button>
        <div className="relative h-full w-12 shrink-0 border-l border-slate-200">
          <select
            id="projectId"
            className="peer absolute inset-0 z-10 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed"
            value={projectId}
            onChange={(event) => onSelectProject(event.target.value)}
            disabled={loading || deletePending}
            aria-label="Switch project"
          >
            {projects.map((project) => (
              <option key={project.id} value={project.id}>
                {project.name}
              </option>
            ))}
          </select>
          <div
            aria-hidden="true"
            className="flex h-full w-full items-center justify-center text-slate-700 transition-colors peer-hover:bg-slate-50"
          >
            <ChevronDown className="size-4" />
          </div>
        </div>
      </div>
      <Button
        type="button"
        variant="outline"
        size="icon"
        className="h-11 w-11 shrink-0 rounded-xl bg-white"
        onClick={onCreateProject}
        disabled={deletePending}
        title="New project"
      >
        <Plus className="size-4" />
      </Button>
      <Button
        type="button"
        variant="destructive"
        size="icon"
        className="h-11 w-11 shrink-0 rounded-xl"
        onClick={onDeleteProject}
        disabled={loading || deletePending || !activeProject}
        title="Delete project"
      >
        {deletePending ? (
          <Loader2 className="size-4 animate-spin" />
        ) : (
          <Trash2 className="size-4" />
        )}
      </Button>
    </div>
  );
}

function ProjectDeleteDialog({
  deleting,
  project,
  onConfirm,
  onOpenChange,
}: {
  deleting: boolean;
  project: ProjectSwitcherProject | null;
  onConfirm: () => void;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={!!project} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Delete project?</DialogTitle>
          <DialogDescription>
            This will permanently delete &ldquo;{project?.name ?? ""}&rdquo; and
            all chat threads in the project. Documents are deleted only when
            they are not linked to another project.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <DialogClose asChild>
            <Button variant="outline" disabled={deleting}>
              Cancel
            </Button>
          </DialogClose>
          <Button
            variant="destructive"
            disabled={deleting || !project}
            onClick={onConfirm}
          >
            {deleting && <Loader2 className="size-4 animate-spin" />}
            Delete
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function RenameProjectForm({
  disabled,
  inputRef,
  name,
  saving,
  onBlur,
  onKeyDown,
  onNameChange,
  onSubmit,
}: {
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  saving: boolean;
  onBlur: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}) {
  return (
    <form className="relative mt-2" onSubmit={onSubmit}>
      <ProjectNameFields
        className="pr-10"
        disabled={disabled}
        inputRef={inputRef}
        name={name}
        onBlur={onBlur}
        onKeyDown={onKeyDown}
        onNameChange={onNameChange}
      />
      {saving && (
        <Loader2 className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
      )}
    </form>
  );
}

function ProjectNameFields({
  className,
  disabled,
  inputRef,
  name,
  onBlur,
  onKeyDown,
  onNameChange,
}: {
  className?: string;
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  onBlur?: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
}) {
  return (
    <Input
      id="projectName"
      ref={inputRef}
      value={name}
      maxLength={255}
      placeholder="Project name"
      disabled={disabled}
      onBlur={onBlur}
      onChange={(event) => onNameChange(event.target.value)}
      onKeyDown={onKeyDown}
      className={cn("h-11 rounded-xl bg-white", className)}
    />
  );
}
