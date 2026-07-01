"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { Toaster } from "@/components/ui/sonner";
import { useProjectWorkspaceSync } from "@/hooks/use-project-workspace-sync";
import { PdfViewerProvider } from "@/providers/PdfViewer";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceE2EBridges } from "./WorkspaceE2EBridges";

export function WorkspacePage({
  initialData,
}: {
  initialData?: InitialWorkspaceData | null;
}) {
  return (
    <WorkspaceQueryClientProvider initialData={initialData}>
      <WorkspacePageRuntime />
    </WorkspaceQueryClientProvider>
  );
}

function WorkspacePageRuntime() {
  return (
    <>
      <Toaster />
      <SelectionProvider>
        <WorkspacePageSelectionRuntime />
      </SelectionProvider>
    </>
  );
}

function WorkspacePageSelectionRuntime() {
  useProjectWorkspaceSync();

  return (
    <PdfViewerProvider>
      {process.env.NEXT_PUBLIC_E2E === "1" && <WorkspaceE2EBridges />}
      <ReaderWorkspace />
    </PdfViewerProvider>
  );
}
