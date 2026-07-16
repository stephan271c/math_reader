"use client";

import { useCallback, useEffect, useState } from "react";
import { FolderPlus, PanelLeftClose } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import type { ProjectRead } from "@/lib/api/backend";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { ProjectFolderRow } from "@/sections/navigation/ProjectFolderRow";
import {
  CreateProjectInlineForm,
  DeleteProjectDialog,
} from "@/sections/navigation/project-management-controls";
import { useCreateProjectDraft } from "@/sections/navigation/use-create-project-draft";
import { useProjectManagementActions } from "@/sections/navigation/use-project-management-actions";
import { SettingsDialog } from "@/sections/navigation/settings-dialog";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";

const DEFAULT_VISIBLE_THREAD_COUNT =
  PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.pagination.initialVisibleCount;

export function ProjectFolderSidebar({
  onCollapse,
}: {
  onCollapse: () => void;
}) {
  const { activeProjectId, apiUrl, loading, projects, threadId } =
    useWorkspaceScope();
  const { selectProjectThread, startNewThreadInProject } =
    useWorkspaceNavigation();
  const projectActions = useProjectActions();
  const [expandedProjectIds, setExpandedProjectIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [visibleThreadCountByProject, setVisibleThreadCountByProject] =
    useState<Record<string, number>>({});
  const { beginProjectAction, deleteDialog, renameAction, requestDelete } =
    useProjectManagementActions({
      apiUrl,
      projectActions,
      projects,
    });
  const requiresProject = !loading && projects.length === 0;

  const createAndSelectProject = useCallback(
    (name: string) =>
      projectActions.createProject(name, {
        preservePendingNewThreadSubmission:
          !threadId && Boolean(activeProjectId),
        select: true,
      }),
    [activeProjectId, projectActions, threadId],
  );
  const createDraft = useCreateProjectDraft({
    apiUrl,
    createAndSelectProject,
    createPending: projectActions.isCreatingProject,
    requiresProject,
  });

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
    setVisibleThreadCountByProject((currentCounts) => {
      const nextCounts: Record<string, number> = {};
      for (const [projectId, visibleCount] of Object.entries(currentCounts)) {
        if (projectIds.has(projectId)) {
          nextCounts[projectId] = visibleCount;
        }
      }
      return Object.keys(nextCounts).length ===
        Object.keys(currentCounts).length
        ? currentCounts
        : nextCounts;
    });
  }, [projects]);

  const toggleProjectExpanded = useCallback((projectId: string) => {
    setExpandedProjectIds((currentProjectIds) => {
      const nextProjectIds = new Set(currentProjectIds);
      if (nextProjectIds.has(projectId)) {
        nextProjectIds.delete(projectId);
      } else {
        nextProjectIds.add(projectId);
      }
      return nextProjectIds;
    });
  }, []);

  const setProjectVisibleThreadCount = useCallback(
    (projectId: string, visibleThreadCount: number) => {
      setVisibleThreadCountByProject((currentCounts) => ({
        ...currentCounts,
        [projectId]: visibleThreadCount,
      }));
    },
    [],
  );

  const selectThread = useCallback(
    (project: ProjectRead, nextThreadId: string) => {
      selectProjectThread(project.id, nextThreadId);
    },
    [selectProjectThread],
  );

  const startNewThread = useCallback(
    (project: ProjectRead) => {
      startNewThreadInProject(project.id);
    },
    [startNewThreadInProject],
  );

  return (
    <>
      <div className="border-b border-slate-200 px-3 py-4">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold uppercase tracking-wider text-slate-500">
              Workspace
            </p>
            <h2 className="truncate text-xl font-semibold text-slate-900">
              Projects
            </h2>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            <SettingsDialog />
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
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
        <div className="flex flex-col gap-2">
          {loading &&
            Array.from({ length: 6 }).map((_, index) => (
              <Skeleton key={index} className="h-11 w-full rounded-xl" />
            ))}

          {createDraft.showingCreate && (
            <div className="rounded-2xl border border-slate-200 bg-slate-50 p-3">
              <label
                htmlFor="projectName"
                className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500"
              >
                New project
              </label>
              <CreateProjectInlineForm
                disabled={projectActions.isCreatingProject}
                inputRef={createDraft.inputRef}
                name={createDraft.name}
                required={requiresProject}
                saving={projectActions.isCreatingProject}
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
              newThreadDisabled={false}
              project={project}
              renamePending={renameAction.isRenamePending(project.id)}
              renaming={renameAction.renamingProjectId === project.id}
              renameName={renameAction.renameName}
              visibleThreadCount={
                visibleThreadCountByProject[project.id] ??
                DEFAULT_VISIBLE_THREAD_COUNT
              }
              onDeleteProject={requestDelete}
              onBeginProjectAction={beginProjectAction}
              onNewThread={startNewThread}
              onRenameCancel={renameAction.cancelRename}
              onRenameNameChange={renameAction.setRenameName}
              onRenameSubmit={renameAction.submitRename}
              onSelectThread={selectThread}
              onStartRename={renameAction.startRename}
              onToggleExpanded={toggleProjectExpanded}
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
