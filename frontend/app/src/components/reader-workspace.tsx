"use client";

import { useMemo, useState } from "react";
import { Menu, MessageSquareText } from "lucide-react";

import { ChatPanel } from "@/components/chat-panel";
import { NavigationSidebar } from "@/components/navigation-sidebar";
import { PdfViewerCenter } from "@/components/pdf-viewer-center";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";
import { cn } from "@/lib/utils";

export function ReaderWorkspace() {
  const [leftMobileOpen, setLeftMobileOpen] = useState(false);
  const [chatMobileOpen, setChatMobileOpen] = useState(false);
  const { projects, projectId } = useProject();
  const { viewerState } = usePdfViewer();

  const activeProject = useMemo(
    () => projects.find((project) => project.id === projectId),
    [projectId, projects],
  );
  const activeDocument = viewerState.activeDocumentId
    ? viewerState.documents?.[viewerState.activeDocumentId] ?? null
    : null;

  return (
    <div className="flex h-screen w-full flex-col overflow-hidden bg-workspace-gradient text-slate-950 lg:grid lg:grid-cols-[320px_minmax(0,1fr)_420px] xl:grid-cols-[320px_minmax(0,1fr)_460px]">
      <aside className="relative z-20 hidden h-full w-[320px] shrink-0 overflow-hidden border-r border-white/70 bg-white/78 backdrop-blur-xl lg:flex">
        <NavigationSidebar />
      </aside>

      <div className="relative z-10 flex min-w-0 flex-1 flex-col transform overflow-hidden">
        <div className="border-b border-white/70 bg-white/60 px-3 py-3 backdrop-blur lg:hidden">
          <div className="flex items-center justify-between gap-3">
            <Button
              variant="outline"
              size="icon"
              onClick={() => setLeftMobileOpen(true)}
            >
              <Menu className="size-4" />
            </Button>

            <div className="min-w-0 flex-1 text-center">
              <p className="truncate text-xs font-semibold uppercase tracking-[0.22em] text-slate-500">
                {activeProject?.name || "Math Reader"}
              </p>
              <p className="truncate text-sm font-semibold text-slate-900">
                {activeDocument?.name || "PDF Workspace"}
              </p>
            </div>

            <Button
              variant="outline"
              size="icon"
              onClick={() => setChatMobileOpen(true)}
            >
              <MessageSquareText className="size-4" />
            </Button>
          </div>
        </div>

        <main className="min-h-0 min-w-0 flex-1 p-3 lg:p-4">
          <div className="h-full min-h-0 min-w-0">
            <PdfViewerCenter />
          </div>
        </main>
      </div>

      <aside
        className={cn(
          "relative z-20 hidden h-full shrink-0 border-l border-white/70 bg-white/82 backdrop-blur-xl lg:flex",
          "w-[420px] xl:w-[460px]",
        )}
      >
        <ChatPanel />
      </aside>

      <Sheet open={leftMobileOpen} onOpenChange={setLeftMobileOpen}>
        <SheetContent
          side="left"
          className="flex w-[92vw] max-w-none flex-col p-0 sm:max-w-md"
        >
          <SheetHeader className="border-b border-slate-200">
            <SheetTitle>Navigation</SheetTitle>
          </SheetHeader>
          <div className="min-h-0 flex-1">
            <NavigationSidebar onNavigate={() => setLeftMobileOpen(false)} />
          </div>
        </SheetContent>
      </Sheet>

      <Sheet open={chatMobileOpen} onOpenChange={setChatMobileOpen}>
        <SheetContent
          side="right"
          className="flex w-[96vw] max-w-none flex-col p-0 sm:max-w-xl"
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Chat</SheetTitle>
          </SheetHeader>
          <div className="min-h-0 flex-1">
            <ChatPanel />
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
