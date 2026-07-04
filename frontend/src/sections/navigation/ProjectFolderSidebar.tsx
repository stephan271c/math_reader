"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { FolderPlus } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { logApiError } from "@/lib/frontend-logger";
import type { ProjectRead } from "@/lib/backend-api";
import type { StartNewChatOptions } from "@/sections/chat/hooks/use-chat-actions";
import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { ProjectFolderRow } from "@/sections/navigation/ProjectFolderRow";
import {
  CreateProjectInlineForm,
  DeleteProjectDialog,
} from "@/sections/navigation/project-management-controls";
import { useCreateProjectDraft } from "@/sections/navigation/use-create-project-draft";
import { useProjectActionController } from "@/sections/navigation/use-project-action-controller";
import { SettingsDialog } from "@/sections/navigation/settings-dialog";

type SelectedProjectDetailTab = "chats" | "documents" | null;

interface ProjectFolderSidebarProps {
  onNewThread: ((options?: StartNewChatOptions) => void) | null;
  onOpenProjectDetail: (
    projectId: string,
    tab: SelectedProjectDetailTab,
  ) => void;
}

const DEFAULT_VISIBLE_THREAD_COUNT = 5;

export function ProjectFolderSidebar({
  onNewThread,
  onOpenProjectDetail,
}: ProjectFolderSidebarProps) {
  const {
    activeProjectId,
    apiUrl,
    loading,
    projects,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const { threadId } = useWorkspaceRouteState();
  const projectActions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const [expandedProjectIds, setExpandedProjectIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [visibleThreadCountByProject, setVisibleThreadCountByProject] =
    useState<Record<string, number>>({});
  const routeActionSequenceRef = useRef(0);
  const projectActionController = useProjectActionController({
    apiUrl,
    projectActions,
    projects,
  });
  const requiresProject = !loading && projects.length === 0;

  const createAndSelectProject = useCallback(
    (name: string) =>
      projectActions.createProject(name, {
        preserveNoThreadDraft: !threadId && Boolean(activeProjectId),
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

  const nextRouteActionSequence = useCallback(() => {
    routeActionSequenceRef.current += 1;
    return routeActionSequenceRef.current;
  }, []);

  const selectThread = useCallback(
    (project: ProjectRead, nextThreadId: string) => {
      const actionSequence = nextRouteActionSequence();
      void projectActions
        .selectProjectThread(project.id, nextThreadId)
        .then(() => {
          if (routeActionSequenceRef.current !== actionSequence) {
            return;
          }
          onOpenProjectDetail(project.id, "chats");
        })
        .catch((error) => {
          logApiError("Failed to select project thread", error);
        });
    },
    [nextRouteActionSequence, onOpenProjectDetail, projectActions],
  );

  const startNewThread = useCallback(
    (project: ProjectRead) => {
      if (!onNewThread) {
        return;
      }
      const actionSequence = nextRouteActionSequence();
      onNewThread({ updateRoute: false });
      void projectActions
        .selectProjectForNewThread(project.id)
        .then(() => {
          if (routeActionSequenceRef.current !== actionSequence) {
            return;
          }
          onOpenProjectDetail(project.id, null);
        })
        .catch((error) => {
          logApiError("Failed to start project thread", error);
        });
    },
    [nextRouteActionSequence, onNewThread, onOpenProjectDetail, projectActions],
  );

  return (
    <>
      <div className="border-b border-slate-200 px-3 py-4 pr-12">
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
              newThreadDisabled={!onNewThread}
              project={project}
              renamePending={projectActionController.renamePending}
              renaming={
                projectActionController.renamingProjectId === project.id
              }
              renameName={projectActionController.renameName}
              visibleThreadCount={
                visibleThreadCountByProject[project.id] ??
                DEFAULT_VISIBLE_THREAD_COUNT
              }
              onDeleteProject={projectActionController.startDelete}
              onNewThread={startNewThread}
              onRenameCancel={projectActionController.cancelRename}
              onRenameNameChange={projectActionController.setRenameName}
              onRenameSubmit={projectActionController.submitRename}
              onSelectThread={selectThread}
              onStartRename={projectActionController.startRename}
              onToggleExpanded={toggleProjectExpanded}
              onVisibleThreadCountChange={setProjectVisibleThreadCount}
            />
          ))}
        </div>
      </div>

      <DeleteProjectDialog
        deleting={projectActionController.deletePending}
        project={projectActionController.pendingDeleteProject}
        onConfirm={projectActionController.confirmDelete}
        onOpenChange={projectActionController.handleDeleteDialogOpenChange}
      />
    </>
  );
}
