"use client";

import { ReaderWorkspace } from "@/sections/workspace/reader-workspace";
import { StreamProvider } from "@/providers/Stream";
import { Toaster } from "@/components/ui/sonner";
import { useProjectWorkspaceSync } from "@/providers/Project";
import { PdfViewerProvider } from "@/providers/PdfViewer";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";
import {
  SelectionProvider,
  usePendingSelectionTestHelper,
} from "@/providers/selection";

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
  usePendingSelectionTestHelper();
  useProjectWorkspaceSync();

  return (
    <PdfViewerProvider>
      <StreamProvider>
        <ReaderWorkspace />
      </StreamProvider>
    </PdfViewerProvider>
  );
}
