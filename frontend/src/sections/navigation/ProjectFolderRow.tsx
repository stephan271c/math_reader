"use client";

import type { MouseEvent } from "react";
import { Folder, FolderOpen, Plus } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { ProjectRead } from "@/lib/api/backend";
import { cn } from "@/lib/utils";
import { ProjectActionMenu } from "@/sections/navigation/ProjectActionMenu";
import { ProjectFolderThreadList } from "@/sections/navigation/ProjectFolderThreadList";
import { RenameProjectInlineForm } from "@/sections/navigation/project-management-controls";

interface ProjectFolderRowRename {
  name: string;
  pending: boolean;
  renaming: boolean;
  onCancel: () => void;
  onNameChange: (name: string) => void;
  onStart: (project: ProjectRead) => void;
  onSubmit: (project: ProjectRead) => void;
}

interface ProjectFolderRowProps {
  active: boolean;
  activeThreadId: string | null;
  apiUrl: string;
  expanded: boolean;
  project: ProjectRead;
  rename: ProjectFolderRowRename;
  visibleThreadCount: number;
  onBeginProjectAction: () => void;
  onDeleteProject: (project: ProjectRead) => void;
  onNewThread: (project: ProjectRead) => void;
  onSelectThread: (project: ProjectRead, threadId: string) => void;
  onToggleExpanded: (projectId: string) => void;
  onVisibleThreadCountChange: (
    projectId: string,
    visibleThreadCount: number,
  ) => void;
}

function stopRowClick(event: MouseEvent) {
  event.stopPropagation();
}

export function ProjectFolderRow({
  active,
  activeThreadId,
  apiUrl,
  expanded,
  project,
  rename,
  visibleThreadCount,
  onBeginProjectAction,
  onDeleteProject,
  onNewThread,
  onSelectThread,
  onToggleExpanded,
  onVisibleThreadCountChange,
}: ProjectFolderRowProps) {
  return (
    <div className="group">
      <div
        className={cn(
          "flex min-h-11 items-center gap-2 rounded-xl border px-2 py-1.5 transition-colors",
          active
            ? "border-[#2F6868]/40 bg-[#2F6868]/8"
            : "border-transparent hover:border-slate-200 hover:bg-slate-50",
          rename.renaming && "border-slate-300 bg-white",
        )}
      >
        {rename.renaming ? (
          <RenameProjectInlineForm
            ariaLabel={`Rename project ${project.name}`}
            disabled={rename.pending}
            inputClassName="h-8 rounded-lg bg-white pr-9 text-sm"
            name={rename.name}
            saving={rename.pending}
            onCancel={rename.onCancel}
            onNameChange={rename.onNameChange}
            onSubmit={() => rename.onSubmit(project)}
          />
        ) : (
          <button
            type="button"
            className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-1 py-1 text-left text-sm font-medium text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2F6868]/35"
            aria-expanded={expanded}
            onClick={() => onToggleExpanded(project.id)}
          >
            {expanded ? (
              <FolderOpen className="size-4 shrink-0 text-[#2F6868]" />
            ) : (
              <Folder className="size-4 shrink-0 text-slate-500" />
            )}
            <span className="truncate">{project.name}</span>
          </button>
        )}

        {!rename.renaming && (
          <div className="flex shrink-0 items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              title={`New thread in ${project.name}`}
              aria-label={`New thread in ${project.name}`}
              onClick={(event) => {
                stopRowClick(event);
                onNewThread(project);
              }}
            >
              <Plus className="size-4" />
            </Button>
            <ProjectActionMenu
              disabled={rename.pending}
              projectName={project.name}
              onBeginProjectAction={onBeginProjectAction}
              onDelete={() => onDeleteProject(project)}
              onRename={() => rename.onStart(project)}
            />
          </div>
        )}
      </div>

      {expanded && (
        <ProjectFolderThreadList
          activeThreadId={activeThreadId}
          apiUrl={apiUrl}
          projectId={project.id}
          visibleThreadCount={visibleThreadCount}
          onSelectThread={(threadId) => onSelectThread(project, threadId)}
          onVisibleThreadCountChange={(nextVisibleThreadCount) =>
            onVisibleThreadCountChange(project.id, nextVisibleThreadCount)
          }
        />
      )}
    </div>
  );
}
