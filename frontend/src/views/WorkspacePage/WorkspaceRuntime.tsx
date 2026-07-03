"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { useProjectWorkspaceSync } from "@/hooks/use-project-workspace-sync";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceE2EBridges } from "./WorkspaceE2EBridges";

export function WorkspaceRuntime() {
  return (
    <>
      <Toaster />
      <SelectionProvider>
        <WorkspaceSelectionRuntime />
      </SelectionProvider>
    </>
  );
}

function WorkspaceSelectionRuntime() {
  useProjectWorkspaceSync();

  return (
    <PdfViewerProvider>
      {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
      <ReaderWorkspace />
    </PdfViewerProvider>
  );
}
