"use client";

import { ProjectFolderSidebar } from "@/sections/navigation/ProjectFolderSidebar";
import { SelectedProjectNavigationPane } from "@/sections/navigation/SelectedProjectNavigationPane";
import {
  useWorkspaceNavigation,
  useWorkspaceNavigationPresentation,
} from "@/sections/workspace/workspace-navigation";

export function NavigationSidebar() {
  const { returnToProjectList } = useWorkspaceNavigation();
  const presentation = useWorkspaceNavigationPresentation();

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {presentation.view === "projects" ? (
        <ProjectFolderSidebar />
      ) : (
        <SelectedProjectNavigationPane
          presentation={presentation}
          onBack={returnToProjectList}
        />
      )}
    </div>
  );
}
