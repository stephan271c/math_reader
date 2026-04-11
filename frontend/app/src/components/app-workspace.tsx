"use client";

import React from "react";
import { ReaderWorkspace } from "@/components/reader-workspace";
import { StreamProvider } from "@/providers/Stream";
import { ThreadProvider } from "@/providers/Thread";
import { Toaster } from "@/components/ui/sonner";
import { ProjectProvider, SelectionProvider } from "@/providers/Project";
import { PdfViewerProvider } from "@/providers/PdfViewer";

export function AppWorkspace() {
  return (
    <>
      <Toaster />
      <ProjectProvider>
        <SelectionProvider>
          <ThreadProvider>
            <StreamProvider>
              <PdfViewerProvider>
                <ReaderWorkspace />
              </PdfViewerProvider>
            </StreamProvider>
          </ThreadProvider>
        </SelectionProvider>
      </ProjectProvider>
    </>
  );
}
