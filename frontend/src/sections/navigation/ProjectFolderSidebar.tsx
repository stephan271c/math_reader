"use client";

import { useEffect, useState } from "react";
import { FolderPlus, PanelLeftClose, Search } from "lucide-react";

import { Button } from "@/components/ui/button";
import { WorkspacePanelHeader } from "@/components/workspace-panel-header";
import { ThemeToggle } from "@/components/theme-toggle";
import { Skeleton } from "@/components/ui/skeleton";
import type { ProjectRead } from "@/lib/api/backend";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { ProjectFolderRow } from "@/sections/navigation/ProjectFolderRow";
import { useProjectFolderExpansion } from "@/sections/navigation/project-folder-expansion";
import {
  CreateProjectInlineForm,
  DeleteProjectDialog,
} from "@/sections/navigation/project-management-controls";
import { useCreateProjectDraft } from "@/sections/navigation/use-create-project-draft";
import { useProjectManagementActions } from "@/sections/navigation/use-project-management-actions";
import { SettingsDialog } from "@/sections/navigation/settings-dialog";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";
import type { ChatSearchScope } from "@/sections/navigation/chat-search-dialog";

const DEFAULT_VISIBLE_THREAD_COUNT =
  PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.pagination.initialVisibleCount;

export function ProjectFolderSidebar({
  onCollapse,
  onSearch,
}: {
  onCollapse: () => void;
  onSearch: (scope: ChatSearchScope, trigger: HTMLElement) => void;
}) {
  const { activeProjectId, apiUrl, loading, projects, threadId } =
    useWorkspaceScope();
  const { selectProject, selectProjectThread, startNewThreadInProject } =
    useWorkspaceNavigation();
  const projectActions = useProjectActions();
  const [expandedProjectIds, setExpandedProjectIds] =
    useProjectFolderExpansion();
  const [visibleThreadCountByProject, setVisibleThreadCountByProject] =
    useState<Record<string, number>>({});
  const { beginProjectAction, deleteDialog, renameAction, requestDelete } =
    useProjectManagementActions({
      projectActions,
      projects,
    });
  const requiresProject = !loading && projects.length === 0;

  const createAndSelectProject = (name: string) =>
    projectActions.createProject(name, {
      preservePendingNewThreadSubmission: !threadId && Boolean(activeProjectId),
      select: true,
    });
  const createDraft = useCreateProjectDraft({
    createAndSelectProject,
    createPending: projectActions.isCreatingProject,
    requiresProject,
    resetKey: activeProjectId,
  });

  const [previousProjects, setPreviousProjects] = useState(projects);
  if (previousProjects !== projects) {
    setPreviousProjects(projects);
    const projectIds = new Set(projects.map((project) => project.id));
    setVisibleThreadCountByProject((currentCounts) => {
      const retained = Object.entries(currentCounts).filter(([id]) =>
        projectIds.has(id),
      );
      return retained.length === Object.keys(currentCounts).length
        ? currentCounts
        : Object.fromEntries(retained);
    });
  }

  useEffect(() => {
    const projectIds = new Set(projects.map((project) => project.id));
    setExpandedProjectIds((currentProjectIds) => {
      const nextProjectIds = new Set(
        [...currentProjectIds].filter((projectId) => projectIds.has(projectId)),
      );
      return nextProjectIds.size === currentProjectIds.size
        ? currentProjectIds
        : nextProjectIds;
    });
  }, [projects, setExpandedProjectIds]);

  const selectProjectRow = (projectId: string) => {
    const isActive = projectId === activeProjectId;
    if (!isActive) void selectProject(projectId);
    setExpandedProjectIds((currentProjectIds) => {
      const nextProjectIds = new Set(currentProjectIds);
      if (isActive && nextProjectIds.has(projectId)) {
        nextProjectIds.delete(projectId);
      } else {
        nextProjectIds.add(projectId);
      }
      return nextProjectIds;
    });
  };

  const setProjectVisibleThreadCount = (
    projectId: string,
    visibleThreadCount: number,
  ) => {
    setVisibleThreadCountByProject((currentCounts) => ({
      ...currentCounts,
      [projectId]: visibleThreadCount,
    }));
  };

  const selectThread = (project: ProjectRead, nextThreadId: string) => {
    selectProjectThread(project.id, nextThreadId);
  };

  const startNewThread = (project: ProjectRead) => {
    startNewThreadInProject(project.id);
  };

  return (
    <>
      <WorkspacePanelHeader>
        <div className="min-w-0">
          <h2 className="truncate text-xl font-semibold text-foreground">
            Projects
          </h2>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <SettingsDialog apiUrl={apiUrl} />
          <ThemeToggle />
          <Button
            type="button"
            variant="ghost"
            size="icon"
            title="Search chats"
            aria-label="Search chats"
            onClick={(event) => onSearch(null, event.currentTarget)}
          >
            <Search className="size-4" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            title="New project"
            aria-label="New project"
            disabled={loading || projectActions.isCreatingProject}
            onClick={createDraft.openDraft}
          >
            <FolderPlus className="size-4" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            title="Collapse navigation panel"
            aria-label="Collapse navigation panel"
            onClick={onCollapse}
          >
            <PanelLeftClose className="size-4" />
          </Button>
        </div>
      </WorkspacePanelHeader>

      <div className="min-h-0 flex-1 overflow-y-auto px-1 py-2">
        <div className="flex flex-col gap-1">
          {loading &&
            Array.from({ length: 6 }).map((_, index) => (
              <Skeleton key={index} className="h-9 w-full rounded-lg" />
            ))}

          {createDraft.showingCreate && (
            <div className="rounded-2xl border border-border bg-muted p-3">
              <label
                htmlFor="projectName"
                className="text-xs font-semibold uppercase tracking-[0.2em] text-muted-foreground"
              >
                New project
              </label>
              <CreateProjectInlineForm
                inputRef={createDraft.inputRef}
                name={createDraft.name}
                pending={projectActions.isCreatingProject}
                required={requiresProject}
                onCancel={createDraft.closeDraft}
                onKeyDown={createDraft.handleKeyDown}
                onNameChange={createDraft.setName}
                onSubmit={createDraft.submit}
              />
            </div>
          )}

          {projects.map((project) => (
            <ProjectFolderRow
              key={project.id}
              active={project.id === activeProjectId}
              activeThreadId={threadId}
              apiUrl={apiUrl}
              expanded={expandedProjectIds.has(project.id)}
              project={project}
              rename={{
                name: renameAction.renameName,
                pending: renameAction.isRenamePending(project.id),
                renaming: renameAction.renamingProjectId === project.id,
                onCancel: renameAction.cancelRename,
                onNameChange: renameAction.setRenameName,
                onStart: renameAction.startRename,
                onSubmit: renameAction.submitRename,
              }}
              visibleThreadCount={
                visibleThreadCountByProject[project.id] ??
                DEFAULT_VISIBLE_THREAD_COUNT
              }
              onDeleteProject={requestDelete}
              onBeginProjectAction={beginProjectAction}
              onNewThread={startNewThread}
              onSelectThread={selectThread}
              onSelectProject={selectProjectRow}
              onVisibleThreadCountChange={setProjectVisibleThreadCount}
            />
          ))}
        </div>
      </div>

      <DeleteProjectDialog
        deleting={deleteDialog.deletePending}
        project={deleteDialog.pendingDeleteProject}
        onConfirm={deleteDialog.confirmDelete}
        onOpenChange={deleteDialog.handleDeleteDialogOpenChange}
      />
    </>
  );
}
