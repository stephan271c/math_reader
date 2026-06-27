"use client";

import React from "react";
import { ReaderWorkspace } from "@/components/reader-workspace";
import { StreamProvider } from "@/providers/Stream";
import { ThreadProvider } from "@/providers/Thread";
import { Toaster } from "@/components/ui/sonner";
import { ProjectProvider, SelectionProvider } from "@/providers/Project";
import { PdfViewerProvider } from "@/providers/PdfViewer";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { WorkspaceQueryClientProvider } from "@/providers/query-client-provider";

export function AppWorkspace({
  initialData,
}: {
  initialData?: InitialWorkspaceData | null;
}) {
  return (
    <WorkspaceQueryClientProvider initialData={initialData}>
      <Toaster />
      <ProjectProvider initialData={initialData}>
        <SelectionProvider>
          <ThreadProvider initialData={initialData}>
            <PdfViewerProvider>
              <StreamProvider>
                <ReaderWorkspace />
              </StreamProvider>
            </PdfViewerProvider>
          </ThreadProvider>
        </SelectionProvider>
      </ProjectProvider>
    </WorkspaceQueryClientProvider>
  );
}
