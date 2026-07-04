"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { FolderPlus } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import type { StartNewChatOptions } from "@/sections/chat/hooks/use-chat-actions";
import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { ProjectFolderRow } from "@/sections/navigation/ProjectFolderRow";
import {
  CreateProjectInlineForm,
  DeleteProjectDialog,
  type ProjectNavigationProject,
} from "@/sections/navigation/project-management-controls";
import { useCreateProjectDraft } from "@/sections/navigation/use-create-project-draft";
import { SettingsDialog } from "@/sections/navigation/settings-dialog";

type SelectedProjectDetailTab = "chats" | "documents" | null;

interface ProjectFolderSidebarProps {
  onNewThread: ((options?: StartNewChatOptions) => void) | null;
  onOpenProjectDetail: (tab: SelectedProjectDetailTab) => void;
}

const DEFAULT_VISIBLE_THREAD_COUNT = 5;

function projectIdentity(project: ProjectRead): ProjectNavigationProject {
  return { id: project.id, name: project.name };
}

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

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
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(
    null,
  );
  const [renameName, setRenameName] = useState("");
  const [pendingDeleteProject, setPendingDeleteProject] =
    useState<ProjectNavigationProject | null>(null);
  const renameRequestRef = useRef<{
    apiUrl: string;
    projectId: string;
  } | null>(null);
  const deleteRequestRef = useRef<{
    apiUrl: string;
    projectId: string;
  } | null>(null);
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
      return Object.keys(nextCounts).length === Object.keys(currentCounts).length
        ? currentCounts
        : nextCounts;
    });
    if (
      renamingProjectId &&
      !projects.some((project) => project.id === renamingProjectId)
    ) {
      setRenamingProjectId(null);
      setRenameName("");
      renameRequestRef.current = null;
    }
    if (
      pendingDeleteProject &&
      !projects.some((project) => project.id === pendingDeleteProject.id)
    ) {
      setPendingDeleteProject(null);
      deleteRequestRef.current = null;
    }
  }, [pendingDeleteProject, projects, renamingProjectId]);

  useEffect(() => {
    setRenamingProjectId(null);
    setRenameName("");
    setPendingDeleteProject(null);
    renameRequestRef.current = null;
    deleteRequestRef.current = null;
  }, [apiUrl]);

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

  const startRename = useCallback((project: ProjectRead) => {
    renameRequestRef.current = null;
    setPendingDeleteProject(null);
    setRenamingProjectId(project.id);
    setRenameName(project.name);
  }, []);

  const cancelRename = useCallback(() => {
    renameRequestRef.current = null;
    setRenamingProjectId(null);
    setRenameName("");
  }, []);

  const submitRename = useCallback(
    (project: ProjectRead) => {
      if (
        renamingProjectId !== project.id ||
        projectActions.isRenamingProject ||
        renameRequestRef.current
      ) {
        return;
      }
      const projectName = normalizeProjectNameDraft(renameName);
      if (!projectName || projectName === normalizeProjectNameDraft(project.name)) {
        cancelRename();
        return;
      }

      const action = { apiUrl, projectId: project.id };
      renameRequestRef.current = action;
      void projectActions
        .renameProject(project.id, projectName)
        .then(() => {
          if (renameRequestRef.current !== action) {
            return;
          }
          renameRequestRef.current = null;
          setRenamingProjectId(null);
          setRenameName("");
        })
        .catch((error) => {
          if (renameRequestRef.current !== action) {
            return;
          }
          renameRequestRef.current = null;
          logApiError("Failed to rename project", error);
          const message =
            error instanceof Error ? error.message : "Project rename failed.";
          toast.error("Could not rename project", {
            description: message,
          });
        });
    },
    [
      apiUrl,
      cancelRename,
      projectActions,
      renameName,
      renamingProjectId,
    ],
  );

  const startDelete = useCallback((project: ProjectRead) => {
    setRenamingProjectId(null);
    setRenameName("");
    renameRequestRef.current = null;
    setPendingDeleteProject(projectIdentity(project));
  }, []);

  const confirmDelete = useCallback(() => {
    if (
      !pendingDeleteProject ||
      projectActions.isDeletingProject ||
      deleteRequestRef.current
    ) {
      return;
    }

    const action = { apiUrl, projectId: pendingDeleteProject.id };
    deleteRequestRef.current = action;
    void projectActions
      .deleteProject(pendingDeleteProject.id)
      .then(() => {
        if (deleteRequestRef.current !== action) {
          return;
        }
        deleteRequestRef.current = null;
        setPendingDeleteProject(null);
        toast.success("Project deleted", {
          description: "The project and its project threads were removed.",
        });
      })
      .catch((error) => {
        if (deleteRequestRef.current !== action) {
          return;
        }
        deleteRequestRef.current = null;
        logApiError("Failed to delete project", error);
        const message =
          error instanceof Error ? error.message : "Project deletion failed.";
        toast.error("Could not delete project", {
          description: message,
        });
      });
  }, [apiUrl, pendingDeleteProject, projectActions]);

  const selectThread = useCallback(
    (project: ProjectRead, nextThreadId: string) => {
      void projectActions
        .selectProjectThread(project.id, nextThreadId)
        .then(() => {
          onOpenProjectDetail("chats");
        })
        .catch((error) => {
          logApiError("Failed to select project thread", error);
        });
    },
    [onOpenProjectDetail, projectActions],
  );

  const startNewThread = useCallback(
    (project: ProjectRead) => {
      if (!onNewThread) {
        return;
      }
      onNewThread({ updateRoute: false });
      void projectActions
        .selectProjectForNewThread(project.id)
        .then(() => {
          onOpenProjectDetail(null);
        })
        .catch((error) => {
          logApiError("Failed to start project thread", error);
        });
    },
    [onNewThread, onOpenProjectDetail, projectActions],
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
              renamePending={projectActions.isRenamingProject}
              renaming={renamingProjectId === project.id}
              renameName={renameName}
              visibleThreadCount={
                visibleThreadCountByProject[project.id] ??
                DEFAULT_VISIBLE_THREAD_COUNT
              }
              onDeleteProject={startDelete}
              onNewThread={startNewThread}
              onRenameCancel={cancelRename}
              onRenameNameChange={setRenameName}
              onRenameSubmit={submitRename}
              onSelectThread={selectThread}
              onStartRename={startRename}
              onToggleExpanded={toggleProjectExpanded}
              onVisibleThreadCountChange={setProjectVisibleThreadCount}
            />
          ))}
        </div>
      </div>

      <DeleteProjectDialog
        deleting={projectActions.isDeletingProject}
        project={pendingDeleteProject}
        onConfirm={confirmDelete}
        onOpenChange={(open) => {
          if (!open && !projectActions.isDeletingProject) {
            setPendingDeleteProject(null);
            deleteRequestRef.current = null;
          }
        }}
      />
    </>
  );
}
