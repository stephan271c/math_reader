"use client";

import { useRef, useState } from "react";

import {
  ChatSearchDialog,
  type ChatSearchScope,
} from "@/sections/navigation/chat-search-dialog";
import { ProjectFolderSidebar } from "@/sections/navigation/ProjectFolderSidebar";
import { SelectedProjectNavigationPane } from "@/sections/navigation/SelectedProjectNavigationPane";
import {
  useWorkspaceNavigation,
  useWorkspaceNavigationPresentation,
} from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";

export function NavigationSidebar({ onCollapse }: { onCollapse: () => void }) {
  const { returnToProjectList, selectProjectThread } = useWorkspaceNavigation();
  const presentation = useWorkspaceNavigationPresentation();
  const { apiUrl } = useWorkspaceScope();
  const searchTriggerRef = useRef<HTMLElement | null>(null);
  const [searchScope, setSearchScope] = useState<ChatSearchScope>(null);
  const [searchOpen, setSearchOpen] = useState(false);

  const openSearch = (scope: ChatSearchScope, trigger: HTMLElement) => {
    searchTriggerRef.current = trigger;
    setSearchScope(scope);
    setSearchOpen(true);
  };

  return (
    <>
      <div className="flex h-full min-h-0 w-full flex-col bg-panel">
        {presentation.view === "projects" ? (
          <ProjectFolderSidebar onCollapse={onCollapse} onSearch={openSearch} />
        ) : (
          <SelectedProjectNavigationPane
            presentation={presentation}
            onBack={returnToProjectList}
            onCollapse={onCollapse}
            onSearch={openSearch}
          />
        )}
      </div>
      <ChatSearchDialog
        apiUrl={apiUrl}
        open={searchOpen}
        restoreFocusRef={searchTriggerRef}
        scope={searchScope}
        onOpenChange={setSearchOpen}
        onSelectResult={selectProjectThread}
      />
    </>
  );
}
