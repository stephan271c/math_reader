"use client";

import type { ReactNode } from "react";
import {
  ArrowLeft,
  FileText,
  MessageSquareText,
  PanelLeftClose,
  Search,
} from "lucide-react";

import { HoverScrollText } from "@/components/ui/hover-scroll-text";
import { Button } from "@/components/ui/button";
import {
  WorkspacePanelHeader,
  WorkspacePanelRow,
} from "@/components/workspace-panel-header";
import { ThemeToggle } from "@/components/theme-toggle";
import { ProjectDocumentsContent } from "@/sections/navigation/ProjectDocumentsContent";
import { ProjectThreadHistory } from "@/sections/navigation/ProjectThreadHistory";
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
        "inline-flex h-full min-w-0 flex-1 items-center justify-center gap-2 px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/35",
        active
          ? "bg-brand/10 text-brand"
          : "bg-card text-foreground/80 hover:bg-muted",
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
  const selectedProjectId = requestedProjectId;
  const selectedProject =
    projects.find((project) => project.id === selectedProjectId) ?? null;
  const projectTitle = selectedProject?.name ?? "Project";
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
      <WorkspacePanelHeader>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label="Back to projects"
          onClick={onBack}
        >
          <ArrowLeft className="size-4" />
        </Button>
        <h2 className="min-w-0 flex-1 text-base font-semibold text-foreground">
          <HoverScrollText>{projectTitle}</HoverScrollText>
        </h2>
        <div className="flex shrink-0 items-center gap-1">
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
      </WorkspacePanelHeader>

      <WorkspacePanelRow className="h-9">
        <div className="flex h-full divide-x divide-border">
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
      </WorkspacePanelRow>

      {!selectedProject && !loading ? (
        <div className="min-h-0 flex-1 px-4 py-4 text-sm text-muted-foreground">
          Project no longer exists.
        </div>
      ) : showingDocuments && selectedProject ? (
        <ProjectDocumentsContent
          apiUrl={apiUrl}
          className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
          projectId={selectedProject.id}
        />
      ) : selectedProject ? (
        <ProjectThreadHistory
          activeThreadId={threadId ?? null}
          apiUrl={apiUrl}
          projectId={selectedProject.id}
          onSelectThread={selectThread}
        />
      ) : (
        <div className="min-h-0 flex-1 px-3 py-3" />
      )}
    </>
  );
}
