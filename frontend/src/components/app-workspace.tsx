"use client";

import React from "react";
import { ReaderWorkspace } from "@/components/reader-workspace";
import { StreamProvider } from "@/providers/Stream";
import { Toaster } from "@/components/ui/sonner";
import { useProjectWorkspaceSync } from "@/providers/Project";
import { PdfViewerProvider } from "@/providers/PdfViewer";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";
import { usePendingSelectionTestHelper } from "@/providers/selection";

export function AppWorkspace({
  initialData,
}: {
  initialData?: InitialWorkspaceData | null;
}) {
  return (
    <WorkspaceQueryClientProvider initialData={initialData}>
      <AppWorkspaceRuntime />
    </WorkspaceQueryClientProvider>
  );
}

function AppWorkspaceRuntime() {
  usePendingSelectionTestHelper();
  useProjectWorkspaceSync();

  return (
    <>
      <Toaster />
      <PdfViewerProvider>
        <StreamProvider>
          <ReaderWorkspace />
        </StreamProvider>
      </PdfViewerProvider>
    </>
  );
}
