"use client";

import { ChevronDown, Loader2, Plus, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { ProjectRead } from "@/lib/backend-api";
import { cn } from "@/lib/utils";

interface ProjectSelectControlProps {
  activeProject: ProjectRead | null;
  deletePending: boolean;
  loading: boolean;
  projectId: string;
  projects: ProjectRead[];
  onCreateProject: () => void;
  onDeleteProject: () => void;
  onRenameProject: () => void;
  onSelectProject: (projectId: string) => void;
}

export function ProjectSelectControl({
  activeProject,
  deletePending,
  loading,
  projectId,
  projects,
  onCreateProject,
  onDeleteProject,
  onRenameProject,
  onSelectProject,
}: ProjectSelectControlProps) {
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
