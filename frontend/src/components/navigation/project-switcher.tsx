"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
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

export function ProjectSwitcher(props: ProjectSwitcherProps) {
  const [creatingProject, setCreatingProject] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [projectSaving, setProjectSaving] = useState(false);
  const [renamingProject, setRenamingProject] = useState(false);
  const [projectRenameName, setProjectRenameName] = useState("");
  const [projectRenameSaving, setProjectRenameSaving] = useState(false);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [projectDeleting, setProjectDeleting] = useState(false);
  const projectNameInputRef = useRef<HTMLInputElement>(null);
  const projectRenameInputRef = useRef<HTMLInputElement>(null);
  const ignoreProjectRenameBlurRef = useRef(false);

  const showProjectCreateForm =
    creatingProject || (!props.loading && props.projects.length === 0);
  const projectControlId =
    showProjectCreateForm || renamingProject ? "projectName" : "projectTitle";

  useEffect(() => {
    if (!showProjectCreateForm) return;
    projectNameInputRef.current?.focus();
  }, [showProjectCreateForm]);

  useEffect(() => {
    if (!renamingProject) return;
    if (!props.activeProject) {
      setRenamingProject(false);
      setProjectRenameName("");
      return;
    }
    ignoreProjectRenameBlurRef.current = false;
    setProjectRenameName(props.activeProject.name);
    window.requestAnimationFrame(() => {
      projectRenameInputRef.current?.focus();
      projectRenameInputRef.current?.select();
    });
  }, [props.activeProject, renamingProject]);

  const handleCreateProject = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = projectName.trim();
    if (!name || projectSaving) return;

    setProjectSaving(true);
    try {
      await props.createProject(name);
      setProjectName("");
      setCreatingProject(false);
    } catch (error) {
      logApiError("Failed to create project", error);
      const message =
        error instanceof Error ? error.message : "Project creation failed.";
      toast.error("Could not create project", {
        description: message,
      });
    } finally {
      setProjectSaving(false);
    }
  };

  const cancelProjectRename = () => {
    setProjectRenameName("");
    setRenamingProject(false);
  };

  const saveProjectRename = async () => {
    const name = projectRenameName.trim();
    if (
      !props.activeProject ||
      !name ||
      name === props.activeProject.name ||
      projectRenameSaving
    ) {
      if (!name || name === props.activeProject?.name) {
        cancelProjectRename();
      }
      return;
    }

    setProjectRenameSaving(true);
    try {
      await props.renameProject(props.activeProject.id, name);
      ignoreProjectRenameBlurRef.current = true;
      setRenamingProject(false);
      setProjectRenameName("");
    } catch (error) {
      logApiError("Failed to rename project", error);
      const message =
        error instanceof Error ? error.message : "Project rename failed.";
      toast.error("Could not rename project", {
        description: message,
      });
    } finally {
      setProjectRenameSaving(false);
    }
  };

  const handleRenameProject = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void saveProjectRename();
  };

  const startProjectRename = () => {
    if (!props.activeProject || props.loading || projectDeleting) return;
    ignoreProjectRenameBlurRef.current = false;
    setProjectRenameName(props.activeProject.name);
    setRenamingProject(true);
  };

  const handleDeleteProject = async () => {
    if (!props.activeProject || projectDeleting) return;
    const targetProject = props.activeProject;
    setProjectDeleting(true);
    try {
      await props.deleteProject(targetProject.id);
      setRenamingProject(false);
      setCreatingProject(false);
      setDeleteDialogOpen(false);
      toast.success("Project deleted", {
        description: "The project and its project threads were removed.",
      });
    } catch (error) {
      logApiError("Failed to delete project", error);
      const message =
        error instanceof Error ? error.message : "Project deletion failed.";
      toast.error("Could not delete project", {
        description: message,
      });
    } finally {
      setProjectDeleting(false);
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
        {showProjectCreateForm ? (
          <form
            className="mt-2 flex items-center gap-2"
            onSubmit={handleCreateProject}
          >
            <Input
              id="projectName"
              ref={projectNameInputRef}
              value={projectName}
              maxLength={255}
              placeholder="Project name"
              disabled={projectSaving || projectDeleting}
              onChange={(event) => setProjectName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== "Escape" || props.projects.length === 0) {
                  return;
                }
                event.preventDefault();
                setProjectName("");
                setCreatingProject(false);
              }}
              className="h-11 rounded-xl bg-white"
            />
            <Button
              type="submit"
              size="icon"
              className="h-11 w-11 shrink-0 bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
              disabled={!projectName.trim() || projectSaving || projectDeleting}
              title="Create project"
            >
              {projectSaving ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <Check className="size-4" />
              )}
            </Button>
            {props.projects.length > 0 && (
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="h-11 w-11 shrink-0"
                disabled={projectSaving || projectDeleting}
                onClick={() => {
                  setProjectName("");
                  setCreatingProject(false);
                }}
                title="Cancel"
              >
                <X className="size-4" />
              </Button>
            )}
          </form>
        ) : renamingProject ? (
          <form className="relative mt-2" onSubmit={handleRenameProject}>
            <Input
              id="projectName"
              ref={projectRenameInputRef}
              value={projectRenameName}
              maxLength={255}
              placeholder="Project name"
              disabled={projectRenameSaving || projectDeleting}
              onChange={(event) => setProjectRenameName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key !== "Escape") {
                  return;
                }
                event.preventDefault();
                ignoreProjectRenameBlurRef.current = true;
                cancelProjectRename();
              }}
              onBlur={() => {
                if (ignoreProjectRenameBlurRef.current) {
                  ignoreProjectRenameBlurRef.current = false;
                  return;
                }
                void saveProjectRename();
              }}
              className="h-11 rounded-xl bg-white pr-10"
            />
            {projectRenameSaving && (
              <Loader2 className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
            )}
          </form>
        ) : (
          <div className="mt-2 flex items-center gap-2">
            <div
              className={cn(
                "flex h-11 min-w-0 flex-1 overflow-hidden rounded-xl border border-slate-300 bg-white shadow-xs transition-colors",
                props.loading || projectDeleting
                  ? "opacity-50"
                  : "hover:border-slate-400 has-[button:focus-visible]:border-ring has-[button:focus-visible]:ring-ring/50 has-[button:focus-visible]:ring-[3px] has-[select:focus-visible]:border-ring has-[select:focus-visible]:ring-ring/50 has-[select:focus-visible]:ring-[3px]",
              )}
            >
              <button
                id="projectTitle"
                type="button"
                className="flex min-w-0 flex-1 items-center px-3 text-left text-sm font-medium text-slate-900 transition-colors hover:bg-slate-50 focus-visible:outline-none disabled:pointer-events-none"
                onClick={startProjectRename}
                disabled={
                  props.loading || projectDeleting || !props.activeProject
                }
                title="Rename project"
                aria-label={
                  props.activeProject
                    ? `Rename project ${props.activeProject.name}`
                    : "Rename project"
                }
              >
                <span className="truncate">
                  {props.activeProject?.name ?? "Select a project"}
                </span>
              </button>
              <div className="relative h-full w-12 shrink-0 border-l border-slate-200">
                <select
                  id="projectId"
                  className="peer absolute inset-0 z-10 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed"
                  value={props.projectId}
                  onChange={(event) => props.setProjectId(event.target.value)}
                  disabled={props.loading || projectDeleting}
                  aria-label="Switch project"
                >
                  {props.projects.map((project) => (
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
              onClick={() => setCreatingProject(true)}
              disabled={projectDeleting}
              title="New project"
            >
              <Plus className="size-4" />
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="icon"
              className="h-11 w-11 shrink-0 rounded-xl"
              onClick={() => setDeleteDialogOpen(true)}
              disabled={
                props.loading || projectDeleting || !props.activeProject
              }
              title="Delete project"
            >
              {projectDeleting ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <Trash2 className="size-4" />
              )}
            </Button>
          </div>
        )}
      </div>
      <Dialog
        open={deleteDialogOpen}
        onOpenChange={(open) => {
          if (!projectDeleting) {
            setDeleteDialogOpen(open);
          }
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete project?</DialogTitle>
            <DialogDescription>
              This will permanently delete &ldquo;{props.activeProject?.name}
              &rdquo; and all chat threads in the project. Documents are deleted
              only when they are not linked to another project.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button variant="outline" disabled={projectDeleting}>
                Cancel
              </Button>
            </DialogClose>
            <Button
              variant="destructive"
              disabled={projectDeleting || !props.activeProject}
              onClick={handleDeleteProject}
            >
              {projectDeleting && <Loader2 className="size-4 animate-spin" />}
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
