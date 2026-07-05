"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { WorkspaceChatBridgeProvider } from "@/sections/workspace/workspace-chat-bridge";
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
      <WorkspaceChatBridgeProvider>
        <WorkspaceNavigationProvider>
          <PdfViewerProvider>
            {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
            <ReaderWorkspace />
          </PdfViewerProvider>
        </WorkspaceNavigationProvider>
      </WorkspaceChatBridgeProvider>
    </WorkspaceScopeProvider>
  );
}
