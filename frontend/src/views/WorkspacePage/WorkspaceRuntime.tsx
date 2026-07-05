"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { ChatRunRegistryProvider } from "@/sections/chat/run/active-chat-run";
import { WorkspaceNavigationChatBoundary } from "@/sections/workspace/workspace-navigation-chat-boundary";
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
  return (
    <WorkspaceScopeProvider>
      <ChatRunRegistryProvider>
        <WorkspaceNavigationChatBoundary>
          <PdfViewerProvider>
            {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
            <ReaderWorkspace />
          </PdfViewerProvider>
        </WorkspaceNavigationChatBoundary>
      </ChatRunRegistryProvider>
    </WorkspaceScopeProvider>
  );
}
