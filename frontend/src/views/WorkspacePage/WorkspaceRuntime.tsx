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
import { WorkspaceE2EBridges } from "./WorkspaceE2EBridges";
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
    <WorkspaceSelectionScope apiUrl={apiUrl} projectId={projectId}>
      <WorkspaceNavigationProvider>
        <ProjectActionsProvider>
          <PdfViewerProvider>
            {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
            <ReaderWorkspace />
          </PdfViewerProvider>
        </ProjectActionsProvider>
      </WorkspaceNavigationProvider>
    </WorkspaceSelectionScope>
  );
}
