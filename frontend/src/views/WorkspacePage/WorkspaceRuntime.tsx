"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import {
  useWorkspaceScope,
  WorkspaceScopeProvider,
} from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import { ChatRuntimeProvider } from "@/sections/chat/runtime/chat-runtime-provider";
import { WorkspaceSelectionScope } from "./workspace-selection-scope";

export function WorkspaceRuntime() {
  return (
    <>
      <Toaster />
      <WorkspaceScopeProvider>
        <ScopedWorkspaceRuntime />
      </WorkspaceScopeProvider>
    </>
  );
}

function ScopedWorkspaceRuntime() {
  const { activeProjectId: projectId, apiUrl } = useWorkspaceScope();

  return (
    <WorkspaceNavigationProvider>
      <ChatRuntimeProvider>
        <WorkspaceSelectionScope apiUrl={apiUrl} projectId={projectId}>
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
