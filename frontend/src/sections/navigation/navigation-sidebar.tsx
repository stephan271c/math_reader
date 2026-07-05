"use client";

import { ProjectFolderSidebar } from "@/sections/navigation/ProjectFolderSidebar";
import { SelectedProjectNavigationPane } from "@/sections/navigation/SelectedProjectNavigationPane";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

export function NavigationSidebar() {
  const { detailState, returnToProjectList, sidebarView } =
    useWorkspaceNavigation();

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {sidebarView === "projects" ? (
        <ProjectFolderSidebar />
      ) : (
        <SelectedProjectNavigationPane
          detailState={detailState}
          onBack={returnToProjectList}
        />
      )}
    </div>
  );
}
