"use client";

import type { ReactNode } from "react";
import {
  ArrowLeft,
  FileText,
  Folder,
  MessageSquareText,
  PanelLeftClose,
  Search,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { ThemeToggle } from "@/components/theme-toggle";
import { useProjectActions } from "@/hooks/use-project-actions";
import { ProjectDocumentsContent } from "@/sections/navigation/ProjectDocumentsContent";
import { ProjectThreadHistory } from "@/sections/navigation/ProjectThreadHistory";
import { ProjectActionMenu } from "@/sections/navigation/ProjectActionMenu";
import { SettingsDialog } from "@/sections/navigation/settings-dialog";
import {
  DeleteProjectDialog,
  RenameProjectInlineForm,
} from "@/sections/navigation/project-management-controls";
import { useProjectManagementActions } from "@/sections/navigation/use-project-management-actions";
import { cn } from "@/lib/utils";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  useWorkspaceNavigation,
  type NavigationPresentation,
  type SelectedProjectHighlightedTab,
} from "@/sections/workspace/workspace-navigation";
import type { ChatSearchScope } from "@/sections/navigation/chat-search-dialog";

interface SelectedProjectNavigationPaneProps {
  presentation: Extract<NavigationPresentation, { view: "project" }>;
  onBack: () => void;
  onCollapse: () => void;
  onSearch: (scope: ChatSearchScope, trigger: HTMLElement) => void;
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
        "inline-flex h-9 flex-1 items-center justify-center gap-2 rounded-lg border px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/35",
        active
          ? "border-brand bg-brand/10 text-brand"
          : "border-border bg-card text-foreground/80 hover:bg-muted",
      )}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

export function SelectedProjectNavigationPane({
  presentation,
  onBack,
  onCollapse,
  onSearch,
}: SelectedProjectNavigationPaneProps) {
  const { apiUrl, loading, projects, requestedProjectId, threadId } =
    useWorkspaceScope();
  const {
    openProjectDocuments,
    selectProjectThread,
    showProjectThreadHistory,
  } = useWorkspaceNavigation();
  const projectActions = useProjectActions();
  const selectedProjectId = requestedProjectId;
  const selectedProject =
    projects.find((project) => project.id === selectedProjectId) ?? null;
  const { beginProjectAction, deleteDialog, renameAction, requestDelete } =
    useProjectManagementActions({
      onDeleteSuccess: onBack,
      projectActions,
      projects,
      resetKey: selectedProjectId,
    });
  const projectTitle = selectedProject?.name ?? "Project";
  const renamingSelectedProject =
    !!selectedProject && renameAction.renamingProjectId === selectedProject.id;
  const selectedTab: SelectedProjectHighlightedTab =
    presentation.highlightedTab;
  const showingDocuments = presentation.content === "documents";

  const selectDetailTab = (
    tab: Exclude<SelectedProjectHighlightedTab, null>,
  ) => {
    if (!selectedProject) {
      return;
    }
    if (tab === "documents") {
      openProjectDocuments();
    } else {
      showProjectThreadHistory();
    }
  };

  const selectThread = (nextThreadId: string) => {
    if (!selectedProject) {
      return undefined;
    }
    selectProjectThread(selectedProject.id, nextThreadId);
    return undefined;
  };

  return (
    <>
      <div className="border-b border-border px-3 py-4">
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
          <Folder className="size-4 shrink-0 text-brand" />
          {renamingSelectedProject && selectedProject ? (
            <RenameProjectInlineForm
              ariaLabel={`Rename project ${selectedProject.name}`}
              inputClassName="h-9 rounded-lg bg-card pr-9 text-sm"
              name={renameAction.renameName}
              pending={renameAction.renamePending}
              onCancel={renameAction.cancelRename}
              onNameChange={renameAction.setRenameName}
              onSubmit={() => renameAction.submitRename(selectedProject)}
            />
          ) : (
            <h2 className="min-w-0 flex-1 truncate text-base font-semibold text-foreground">
              {projectTitle}
            </h2>
          )}
          <div className="flex shrink-0 items-center gap-1">
            <SettingsDialog apiUrl={apiUrl} />
            <ThemeToggle />
            {selectedProject ? (
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="size-8 text-muted-foreground hover:bg-accent hover:text-foreground"
                title={showingDocuments ? "Search documents" : "Search chats"}
                aria-label={
                  showingDocuments ? "Search documents" : "Search chats"
                }
                onClick={(event) =>
                  onSearch(
                    {
                      projectId: selectedProject.id,
                      projectName: selectedProject.name,
                    },
                    event.currentTarget,
                  )
                }
              >
                <Search className="size-4" />
              </Button>
            ) : null}
            {selectedProject && (
              <ProjectActionMenu
                disabled={renameAction.renamePending}
                projectName={selectedProject.name}
                onBeginProjectAction={beginProjectAction}
                onDelete={() => requestDelete(selectedProject)}
                onRename={() => renameAction.startRename(selectedProject)}
              />
            )}
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="size-8 text-muted-foreground hover:bg-accent hover:text-foreground"
              title="Collapse navigation panel"
              aria-label="Collapse navigation panel"
              onClick={onCollapse}
            >
              <PanelLeftClose className="size-4" />
            </Button>
          </div>
        </div>
      </div>

      <div className="border-b border-border px-3 py-3">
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
        <div className="min-h-0 flex-1 px-4 py-4 text-sm text-muted-foreground">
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
        deleting={deleteDialog.deletePending}
        project={deleteDialog.pendingDeleteProject}
        onConfirm={deleteDialog.confirmDelete}
        onOpenChange={deleteDialog.handleDeleteDialogOpenChange}
      />
    </>
  );
}
