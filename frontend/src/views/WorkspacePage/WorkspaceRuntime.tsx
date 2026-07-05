"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { ChatRunRegistryProvider } from "@/sections/chat/run/active-chat-run";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { useNoThreadDraftResetBoundary } from "@/sections/workspace/no-thread-draft-reset-boundary";
import { WorkspaceE2EBridges } from "./WorkspaceE2EBridges";

export function WorkspaceRuntime() {
  return (
    <>
      <Toaster />
      <SelectionProvider>
        <WorkspaceLifecycleRuntime />
      </SelectionProvider>
    </>
  );
}

function WorkspaceLifecycleRuntime() {
  const draftResetBoundary = useNoThreadDraftResetBoundary();

  return (
    <WorkspaceScopeProvider>
      <ChatRunRegistryProvider>
        <WorkspaceNavigationProvider
          noThreadDraftReset={draftResetBoundary.noThreadDraftReset}
        >
          <PdfViewerProvider>
            {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
            <ReaderWorkspace
              draftResetBoundary={draftResetBoundary}
              provideNavigationBoundary={false}
            />
          </PdfViewerProvider>
        </WorkspaceNavigationProvider>
      </ChatRunRegistryProvider>
    </WorkspaceScopeProvider>
  );
}
