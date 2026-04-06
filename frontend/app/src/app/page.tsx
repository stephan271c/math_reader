"use client";

import { Thread } from "@/components/thread";
import { StreamProvider } from "@/providers/Stream";
import { ThreadProvider } from "@/providers/Thread";
import { Toaster } from "@/components/ui/sonner";
import React from "react";
import { ProjectProvider, SelectionProvider } from "@/providers/Project";
import { ProjectToolbar } from "@/components/project-toolbar";

export default function DemoPage(): React.ReactNode {
  return (
    <React.Suspense fallback={<div>Loading (layout)...</div>}>
      <Toaster />
      <ProjectProvider>
        <SelectionProvider>
          <ThreadProvider>
            <StreamProvider>
              <div className="flex h-screen flex-col">
                <ProjectToolbar />
                <div className="min-h-0 flex-1">
                  <Thread />
                </div>
              </div>
            </StreamProvider>
          </ThreadProvider>
        </SelectionProvider>
      </ProjectProvider>
    </React.Suspense>
  );
}
