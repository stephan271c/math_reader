"use client";

import { useState } from "react";

import type { StartNewChatOptions } from "@/sections/chat/hooks/use-chat-actions";
import { ProjectFolderSidebar } from "@/sections/navigation/ProjectFolderSidebar";
import {
  SelectedProjectNavigationPane,
  type SelectedProjectDetailTab,
} from "@/sections/navigation/SelectedProjectNavigationPane";

type SidebarView = "projects" | "project-detail";
type StartNewThreadCommand = (options?: StartNewChatOptions) => void;

export function NavigationSidebar(props: {
  onNewThread: StartNewThreadCommand | null;
}) {
  const [sidebarView, setSidebarView] = useState<SidebarView>("projects");
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(
    null,
  );
  const [selectedProjectDetailTab, setSelectedProjectDetailTab] =
    useState<SelectedProjectDetailTab>(null);

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {sidebarView === "projects" ? (
        <ProjectFolderSidebar
          onNewThread={props.onNewThread}
          onOpenProjectDetail={(projectId, tab) => {
            setSelectedProjectId(projectId);
            setSelectedProjectDetailTab(tab);
            setSidebarView("project-detail");
          }}
        />
      ) : (
        <SelectedProjectNavigationPane
          selectedProjectId={selectedProjectId}
          selectedTab={selectedProjectDetailTab}
          onNewThread={props.onNewThread}
          onBack={() => setSidebarView("projects")}
          onSelectedTabChange={setSelectedProjectDetailTab}
        />
      )}
    </div>
  );
}
