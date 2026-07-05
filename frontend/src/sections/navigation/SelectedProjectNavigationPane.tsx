"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  type FocusEvent,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import {
  ArrowLeft,
  FileText,
  Folder,
  Loader2,
  MessageSquareText,
  Plus,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useProjectActions } from "@/hooks/use-project-actions";
import { ProjectDocumentsContent } from "@/sections/navigation/ProjectDocumentsContent";
import { ProjectThreadHistory } from "@/sections/navigation/ProjectThreadHistory";
import { ProjectActionMenu } from "@/sections/navigation/ProjectActionMenu";
import { DeleteProjectDialog } from "@/sections/navigation/project-management-controls";
import { useProjectActionController } from "@/sections/navigation/use-project-action-controller";
import { cn } from "@/lib/utils";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  useWorkspaceNavigation,
  type SelectedProjectDetailState,
  type SelectedProjectHighlightedTab,
} from "@/sections/workspace/workspace-navigation";

interface SelectedProjectNavigationPaneProps {
  detailState: SelectedProjectDetailState | null;
  onBack: () => void;
}

function DetailTabButton({
  active,
  children,
  onClick,
}: {
  active: boolean;
  children: ReactNode;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      className={cn(
        "inline-flex h-9 flex-1 items-center justify-center gap-2 rounded-lg border px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2F6868]/35",
        active
          ? "border-[#2F6868] bg-[#2F6868]/10 text-[#1F5151]"
          : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50",
      )}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

export function SelectedProjectNavigationPane({
  detailState,
  onBack,
}: SelectedProjectNavigationPaneProps) {
  const {
    activeProjectId,
    apiUrl,
    loading,
    navigationInputs,
    projects,
    requestedProjectId,
    threadId,
  } = useWorkspaceScope();
  const {
    openProjectDocuments,
    selectProjectThread,
    showProjectThreadHistory,
    startNewThreadInProject,
  } = useWorkspaceNavigation();
  const projectActions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState: navigationInputs.setProjectScopedRouteState,
  });
  const selectedProjectId = detailState?.projectId ?? null;
  const selectedProject = useMemo(
    () => projects.find((project) => project.id === selectedProjectId) ?? null,
    [projects, selectedProjectId],
  );
  const handleDeleteSuccess = useCallback(() => {
    onBack();
  }, [onBack]);
  const projectActionController = useProjectActionController({
    apiUrl,
    onDeleteSuccess: handleDeleteSuccess,
    projectActions,
    projects,
    resetKey: selectedProjectId,
  });
  const renameInputRef = useRef<HTMLInputElement>(null);
  const projectTitle = selectedProject?.name ?? "Project";
  const renamingSelectedProject =
    !!selectedProject &&
    projectActionController.renamingProjectId === selectedProject.id;
  const selectedTab: SelectedProjectHighlightedTab =
    detailState?.highlightedTab ?? null;
  const showingDocuments = detailState?.content === "documents";

  useEffect(() => {
    if (!renamingSelectedProject) return;
    const animationFrame = window.requestAnimationFrame(() => {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [renamingSelectedProject]);

  const selectDetailTab = useCallback(
    (tab: Exclude<SelectedProjectHighlightedTab, null>) => {
      if (!selectedProject) {
        return;
      }
      if (tab === "documents") {
        openProjectDocuments(selectedProject.id);
      } else {
        showProjectThreadHistory(selectedProject.id);
      }
    },
    [openProjectDocuments, selectedProject, showProjectThreadHistory],
  );

  const startNewThread = useCallback(() => {
    if (!selectedProject) {
      return;
    }
    startNewThreadInProject(selectedProject.id);
  }, [selectedProject, startNewThreadInProject]);

  const selectThread = useCallback(
    (nextThreadId: string) => {
      if (!selectedProject) {
        return undefined;
      }
      selectProjectThread(selectedProject.id, nextThreadId);
      return undefined;
    },
    [selectProjectThread, selectedProject],
  );

  const handleRenameSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (selectedProject) {
      projectActionController.submitRename(selectedProject);
    }
  };

  const handleRenameBlur = (event: FocusEvent<HTMLFormElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    if (selectedProject) {
      projectActionController.submitRename(selectedProject);
    }
  };

  const handleRenameKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape") {
      return;
    }
    event.preventDefault();
    projectActionController.cancelRename();
  };

  return (
    <>
      <div className="border-b border-slate-200 px-3 py-4 pr-12">
        <div className="flex min-h-10 items-center gap-2">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Back to projects"
            onClick={onBack}
          >
            <ArrowLeft className="size-4" />
          </Button>
          <Folder className="size-4 shrink-0 text-[#2F6868]" />
          {renamingSelectedProject && selectedProject ? (
            <form
              className="relative min-w-0 flex-1"
              onBlur={handleRenameBlur}
              onSubmit={handleRenameSubmit}
            >
              <Input
                ref={renameInputRef}
                value={projectActionController.renameName}
                maxLength={255}
                disabled={projectActionController.renamePending}
                aria-label={`Rename project ${selectedProject.name}`}
                className="h-9 rounded-lg bg-white pr-9 text-sm"
                onChange={(event) =>
                  projectActionController.setRenameName(event.target.value)
                }
                onKeyDown={handleRenameKeyDown}
              />
              {projectActionController.renamePending && (
                <Loader2 className="pointer-events-none absolute right-2 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
              )}
            </form>
          ) : (
            <h2 className="min-w-0 flex-1 truncate text-base font-semibold text-slate-900">
              {projectTitle}
            </h2>
          )}
          <div className="flex shrink-0 items-center gap-1">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              title={`New thread in ${projectTitle}`}
              aria-label={`New thread in ${projectTitle}`}
              disabled={!selectedProject}
              onClick={startNewThread}
            >
              <Plus className="size-4" />
            </Button>
            {selectedProject && (
              <ProjectActionMenu
                disabled={projectActionController.renamePending}
                projectName={selectedProject.name}
                onDelete={() =>
                  projectActionController.startDelete(selectedProject)
                }
                onRename={() =>
                  projectActionController.startRename(selectedProject)
                }
              />
            )}
          </div>
        </div>
      </div>

      <div className="border-b border-slate-200 px-3 py-3">
        <div className="flex gap-2">
          <DetailTabButton
            active={selectedTab === "chats"}
            onClick={() => selectDetailTab("chats")}
          >
            <MessageSquareText className="size-4" />
            Chats
          </DetailTabButton>
          <DetailTabButton
            active={selectedTab === "documents"}
            onClick={() => selectDetailTab("documents")}
          >
            <FileText className="size-4" />
            Documents
          </DetailTabButton>
        </div>
      </div>

      {!selectedProject && !loading ? (
        <div className="min-h-0 flex-1 px-4 py-4 text-sm text-slate-600">
          Project no longer exists.
        </div>
      ) : showingDocuments && selectedProject ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
          <ProjectDocumentsContent
            apiUrl={apiUrl}
            projectId={selectedProject.id}
          />
        </div>
      ) : selectedProject ? (
        <ProjectThreadHistory
          activeThreadId={threadId ?? null}
          apiUrl={apiUrl}
          className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
          projectId={selectedProject.id}
          onSelectThread={selectThread}
        />
      ) : (
        <div className="min-h-0 flex-1 px-3 py-3" />
      )}

      <DeleteProjectDialog
        deleting={projectActionController.deletePending}
        project={projectActionController.pendingDeleteProject}
        onConfirm={projectActionController.confirmDelete}
        onOpenChange={projectActionController.handleDeleteDialogOpenChange}
      />
    </>
  );
}
