"use client";

import React from "react";

import { ReaderWorkspace } from "@/components/reader-workspace";
import { StreamProvider } from "@/providers/Stream";
import { ThreadProvider } from "@/providers/Thread";
import { Toaster } from "@/components/ui/sonner";
import { ProjectProvider, SelectionProvider } from "@/providers/Project";
import { PdfViewerProvider } from "@/providers/PdfViewer";

export default function DemoPage(): React.ReactNode {
  return (
    <React.Suspense fallback={<div>Loading (layout)...</div>}>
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
    </React.Suspense>
  );
}
