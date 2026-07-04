"use client";

import {
  useEffect,
  useRef,
  type FormEvent,
  type FocusEvent,
  type KeyboardEvent,
  type MouseEvent,
} from "react";
import { Folder, FolderOpen, Loader2, Plus } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { ProjectRead } from "@/lib/backend-api";
import { cn } from "@/lib/utils";
import { ProjectActionMenu } from "@/sections/navigation/ProjectActionMenu";
import { ProjectFolderThreadList } from "@/sections/navigation/ProjectFolderThreadList";

interface ProjectFolderRowProps {
  active: boolean;
  activeThreadId: string | null;
  apiUrl: string;
  expanded: boolean;
  newThreadDisabled: boolean;
  project: ProjectRead;
  renamePending: boolean;
  renaming: boolean;
  renameName: string;
  visibleThreadCount: number;
  onDeleteProject: (project: ProjectRead) => void;
  onNewThread: (project: ProjectRead) => void;
  onRenameCancel: () => void;
  onRenameNameChange: (name: string) => void;
  onRenameSubmit: (project: ProjectRead) => void;
  onSelectThread: (project: ProjectRead, threadId: string) => void;
  onStartRename: (project: ProjectRead) => void;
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
  newThreadDisabled,
  project,
  renamePending,
  renaming,
  renameName,
  visibleThreadCount,
  onDeleteProject,
  onNewThread,
  onRenameCancel,
  onRenameNameChange,
  onRenameSubmit,
  onSelectThread,
  onStartRename,
  onToggleExpanded,
  onVisibleThreadCountChange,
}: ProjectFolderRowProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!renaming) return;
    const animationFrame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [renaming]);

  const handleRenameSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onRenameSubmit(project);
  };

  const handleRenameBlur = (event: FocusEvent<HTMLFormElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    onRenameSubmit(project);
  };

  const handleRenameKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape") {
      return;
    }
    event.preventDefault();
    onRenameCancel();
  };

  return (
    <div className="group">
      <div
        className={cn(
          "flex min-h-11 items-center gap-2 rounded-xl border px-2 py-1.5 transition-colors",
          active
            ? "border-[#2F6868]/40 bg-[#2F6868]/8"
            : "border-transparent hover:border-slate-200 hover:bg-slate-50",
          renaming && "border-slate-300 bg-white",
        )}
      >
        {renaming ? (
          <form
            className="relative min-w-0 flex-1"
            onBlur={handleRenameBlur}
            onSubmit={handleRenameSubmit}
          >
            <Input
              ref={inputRef}
              value={renameName}
              maxLength={255}
              disabled={renamePending}
              aria-label={`Rename project ${project.name}`}
              className="h-8 rounded-lg bg-white pr-9 text-sm"
              onChange={(event) => onRenameNameChange(event.target.value)}
              onKeyDown={handleRenameKeyDown}
            />
            {renamePending && (
              <Loader2 className="pointer-events-none absolute right-2 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
            )}
          </form>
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

        {!renaming && (
          <div className="flex shrink-0 items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              title={`New thread in ${project.name}`}
              aria-label={`New thread in ${project.name}`}
              disabled={newThreadDisabled}
              onClick={(event) => {
                stopRowClick(event);
                onNewThread(project);
              }}
            >
              <Plus className="size-4" />
            </Button>
            <ProjectActionMenu
              disabled={renamePending}
              projectName={project.name}
              onDelete={() => onDeleteProject(project)}
              onRename={() => onStartRename(project)}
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
