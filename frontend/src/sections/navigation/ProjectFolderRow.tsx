"use client";

import type { MouseEvent } from "react";
import { Folder, FolderOpen, Plus } from "lucide-react";

import { HoverScrollText } from "@/components/ui/hover-scroll-text";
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
  onSelectProject: (projectId: string) => void;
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
  onSelectProject,
  onVisibleThreadCountChange,
}: ProjectFolderRowProps) {
  return (
    <div className="group">
      <div
        data-hover-scroll
        className={cn(
          "flex min-h-9 items-center gap-1 rounded-lg border pl-2 pr-0.5 transition-colors",
          active
            ? "border-brand/40 bg-brand/8"
            : "border-transparent hover:border-border hover:bg-muted",
          rename.renaming && "border-border bg-card",
        )}
      >
        {rename.renaming ? (
          <RenameProjectInlineForm
            ariaLabel={`Rename project ${project.name}`}
            inputClassName="h-8 rounded-lg bg-card pr-9 text-sm"
            name={rename.name}
            pending={rename.pending}
            onCancel={rename.onCancel}
            onNameChange={rename.onNameChange}
            onSubmit={() => rename.onSubmit(project)}
          />
        ) : (
          <button
            type="button"
            className="flex min-w-0 flex-1 items-center gap-2 rounded-lg px-1 py-1 text-left text-sm font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/35"
            aria-expanded={expanded}
            aria-current={active ? "true" : undefined}
            onClick={() => onSelectProject(project.id)}
          >
            {expanded ? (
              <FolderOpen className="size-4 shrink-0 text-brand" />
            ) : (
              <Folder className="size-4 shrink-0 text-muted-foreground" />
            )}
            <HoverScrollText>{project.name}</HoverScrollText>
          </button>
        )}

        {!rename.renaming && (
          <div className="flex shrink-0 items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 text-muted-foreground hover:bg-accent hover:text-foreground"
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
