"use client";

import { useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { DocumentSearchDialog } from "@/sections/navigation/document-search-dialog";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import type { ProjectDocumentSearchResultRead } from "@/lib/api-client/types.gen";
import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";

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
  const { apiUrl, requestedProjectId } = useWorkspaceScope();
  const queryClient = useQueryClient();
  const { openDocument, activateDocument, viewerIdentity } =
    usePdfViewerDocument();
  const searchTriggerRef = useRef<HTMLElement | null>(null);
  const [searchScope, setSearchScope] = useState<ChatSearchScope>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchKind, setSearchKind] = useState<"chats" | "documents">("chats");

  const openSearch = (scope: ChatSearchScope, trigger: HTMLElement) => {
    setSearchKind("chats");
    searchTriggerRef.current = trigger;
    setSearchScope(scope);
    setSearchOpen(true);
  };
  const showingDocuments =
    presentation.view === "project" && presentation.content === "documents";
  const documentSearchOpen =
    searchOpen &&
    searchKind === "documents" &&
    showingDocuments &&
    searchScope?.projectId === requestedProjectId;
  const selectDocument = async (document: ProjectDocumentSearchResultRead) => {
    if (!searchScope || searchScope.projectId !== requestedProjectId) return;
    const projectId = searchScope.projectId;
    // Make an unloaded result available to workspace persistence/hydration without
    // changing the ordinary list cursor or throwing away its loaded pages.
    const key = queryKeys.projectDocuments(projectId);
    const cached =
      queryClient.getQueryData<ProjectDocumentSummaryRead[]>(key) ?? [];
    if (!cached.some((item) => item.id === document.id)) {
      queryClient.setQueryData(key, [...cached, document]);
      queryClient.setQueryData<string[]>(
        queryKeys.projectDocumentHydrationIds(projectId),
        (ids = []) => [...new Set([...ids, document.id])],
      );
    } else {
      queryClient.setQueryData(
        key,
        cached.map((item) => (item.id === document.id ? document : item)),
      );
    }
    const viewerId = viewerIdentity.openViewerDocumentIdForBackendId(
      document.id,
    );
    if (viewerId) activateDocument(viewerId);
    else await openDocument(document);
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
            onSearch={(scope, trigger) => {
              openSearch(scope, trigger);
              setSearchKind(showingDocuments ? "documents" : "chats");
            }}
          />
        )}
      </div>
      <ChatSearchDialog
        apiUrl={apiUrl}
        open={
          searchOpen &&
          searchKind === "chats" &&
          !showingDocuments &&
          (searchScope === null
            ? presentation.view === "projects"
            : searchScope.projectId === requestedProjectId)
        }
        restoreFocusRef={searchTriggerRef}
        scope={searchScope}
        onOpenChange={setSearchOpen}
        onSelectResult={selectProjectThread}
      />
      {searchScope ? (
        <DocumentSearchDialog
          key={searchScope.projectId}
          apiUrl={apiUrl}
          open={documentSearchOpen}
          restoreFocusRef={searchTriggerRef}
          scope={searchScope}
          onOpenChange={setSearchOpen}
          onSelectResult={selectDocument}
        />
      ) : null}
    </>
  );
}
