"use client";

import type { ReactNode } from "react";
import { ArrowLeft, FileText, MessageSquareText } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectActions } from "@/hooks/use-project-actions";
import { ProjectDocumentsContent } from "@/sections/navigation/ProjectDocumentsContent";
import { ProjectThreadHistory } from "@/sections/navigation/ProjectThreadHistory";
import { cn } from "@/lib/utils";

export type SelectedProjectDetailTab = "chats" | "documents" | null;

interface SelectedProjectNavigationPaneProps {
  selectedTab: SelectedProjectDetailTab;
  onBack: () => void;
  onSelectedTabChange: (tab: SelectedProjectDetailTab) => void;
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
  selectedTab,
  onBack,
  onSelectedTabChange,
}: SelectedProjectNavigationPaneProps) {
  const {
    activeProject,
    activeProjectId,
    apiUrl,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const projectActions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const projectTitle = activeProject?.name ?? "Project";
  const showingDocuments = selectedTab === "documents";

  return (
    <>
      <div className="border-b border-slate-200 px-3 py-4 pr-12">
        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label="Back to projects"
            onClick={onBack}
          >
            <ArrowLeft className="size-4" />
          </Button>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold uppercase tracking-wider text-slate-500">
              Project
            </p>
            <h2 className="truncate text-xl font-semibold text-slate-900">
              {projectTitle}
            </h2>
          </div>
        </div>
      </div>

      <div className="border-b border-slate-200 px-3 py-3">
        <div className="flex gap-2">
          <DetailTabButton
            active={selectedTab === "chats"}
            onClick={() => onSelectedTabChange("chats")}
          >
            <MessageSquareText className="size-4" />
            Chats
          </DetailTabButton>
          <DetailTabButton
            active={selectedTab === "documents"}
            onClick={() => onSelectedTabChange("documents")}
          >
            <FileText className="size-4" />
            Documents
          </DetailTabButton>
        </div>
      </div>

      {showingDocuments ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
          <ProjectDocumentsContent />
        </div>
      ) : (
        <ProjectThreadHistory
          className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
          onSelectThread={(threadId) => {
            onSelectedTabChange("chats");
            return projectActions.selectProjectThread(activeProjectId, threadId);
          }}
        />
      )}
    </>
  );
}
