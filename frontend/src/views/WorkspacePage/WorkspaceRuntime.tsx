"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope-provider";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import { ChatRuntimeProvider } from "@/sections/chat/runtime/chat-runtime-provider";
import { WorkspaceSelectionScope } from "./workspace-selection-scope";
import { DEFAULT_API_URL } from "@/lib/chat/config";

export function WorkspaceRuntime() {
  return (
    <>
      <Toaster />
      <WorkspaceScopeProvider apiUrl={DEFAULT_API_URL}>
        <ScopedWorkspaceRuntime />
      </WorkspaceScopeProvider>
    </>
  );
}

function ScopedWorkspaceRuntime() {
  const { activeProjectId: projectId } = useWorkspaceScope();

  return (
    <WorkspaceNavigationProvider>
      <ChatRuntimeProvider>
        <WorkspaceSelectionScope projectId={projectId}>
          <ProjectActionsProvider>
            <PdfViewerProvider>
              <ReaderWorkspace />
            </PdfViewerProvider>
          </ProjectActionsProvider>
        </WorkspaceSelectionScope>
      </ChatRuntimeProvider>
    </WorkspaceNavigationProvider>
  );
}
