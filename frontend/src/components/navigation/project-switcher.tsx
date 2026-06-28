"use client";

import {
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
  useEffect,
  useRef,
  useState,
} from "react";
import { Check, ChevronDown, Loader2, Plus, Trash2, X } from "lucide-react";
import { toast } from "sonner";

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
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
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

type ProjectSwitcherProject = {
  id: string;
  name: string;
};

type PendingOperation = "create" | "rename" | "delete" | null;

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
  const [renamingProject, setRenamingProject] =
    useState<ProjectSwitcherProject | null>(null);
  const [renameName, setRenameName] = useState("");
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectSwitcherProject | null>(null);
  const [pendingOperation, setPendingOperation] =
    useState<PendingOperation>(null);

  const activeProject = props.activeProject
    ? projectIdentity(props.activeProject)
    : null;
  const activeProjectId = activeProject?.id;
  const activeProjectName = activeProject?.name;
  const requiresProject = !props.loading && props.projects.length === 0;
  const showingCreate = requiresProject || createDraftOpen;
  const createPending = pendingOperation === "create";
  const renamePending = pendingOperation === "rename";
  const deletePending = pendingOperation === "delete";
  const projectControlId =
    showingCreate || renamingProject ? "projectName" : "projectTitle";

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
    if (!renamingProject) return;
    const animationFrame = window.requestAnimationFrame(() => {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [renamingProject?.id]);

  useEffect(() => {
    if (!renamingProject) return;
    if (
      !activeProjectId ||
      activeProjectName === undefined ||
      activeProjectId !== renamingProject.id
    ) {
      ignoreProjectRenameBlurRef.current = true;
      setRenamingProject(null);
      setRenameName("");
      return;
    }
    if (activeProjectName !== renamingProject.name) {
      setRenamingProject({ id: activeProjectId, name: activeProjectName });
      setRenameName(activeProjectName);
    }
  }, [
    activeProjectId,
    activeProjectName,
    renamingProject?.id,
    renamingProject?.name,
  ]);

  useEffect(() => {
    if (requiresProject || createDraftOpen) return;
    setCreateName("");
  }, [createDraftOpen, requiresProject]);

  const closeCreateDraft = () => {
    setCreateDraftOpen(false);
    setCreateName("");
  };

  const runIfMounted = (sideEffect: () => void) => {
    if (!mountedRef.current) return;
    sideEffect();
  };

  const cancelRenameDraft = () => {
    ignoreProjectRenameBlurRef.current = true;
    setRenamingProject(null);
    setRenameName("");
  };

  const submitCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = normalizeProjectNameDraft(createName);
    if (!name || createPending) return;

    setPendingOperation("create");
    try {
      await props.createProject(name);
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
    } finally {
      runIfMounted(() => {
        setPendingOperation((current) =>
          current === "create" ? null : current,
        );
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
    setRenamingProject(activeProject);
    setRenameName(activeProject.name);
  };

  const submitRenameDraft = async () => {
    if (!renamingProject || renamePending) {
      ignoreProjectRenameBlurRef.current = false;
      return;
    }

    const name = normalizeProjectNameDraft(renameName);
    if (!name || name === normalizeProjectNameDraft(renamingProject.name)) {
      cancelRenameDraft();
      return;
    }

    setPendingOperation("rename");
    try {
      await props.renameProject(renamingProject.id, name);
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
    } finally {
      runIfMounted(() => {
        setPendingOperation((current) =>
          current === "rename" ? null : current,
        );
      });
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
    setPendingOperation("delete");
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
    } finally {
      runIfMounted(() => {
        setPendingOperation((current) =>
          current === "delete" ? null : current,
        );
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
          <CreateProjectForm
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
          <RenameProjectForm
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
          <ProjectSelectView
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
      <ProjectDeleteDialog
        deleting={deletePending}
        project={pendingDeleteProject}
        onConfirm={() => void confirmDelete()}
        onOpenChange={handleDeleteOpenChange}
      />
    </>
  );
}

function CreateProjectForm({
  disabled,
  inputRef,
  name,
  required,
  saving,
  onCancel,
  onKeyDown,
  onNameChange,
  onSubmit,
}: {
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  required: boolean;
  saving: boolean;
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
      {!required && (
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
