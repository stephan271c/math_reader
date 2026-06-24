"use client";

import dynamic from "next/dynamic";
import { useCallback, useMemo, useState } from "react";

import { ChatPanel } from "@/components/chat-panel";
import { NavigationSidebar } from "@/components/navigation-sidebar";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { DesktopWorkspaceShell } from "@/components/workspace/desktop-workspace-shell";
import {
  MobileWorkspaceHeader,
  MobileWorkspaceSheets,
} from "@/components/workspace/mobile-workspace-shell";
import { useResizableWorkspaceLayout } from "@/components/workspace/use-resizable-workspace-layout";
import { cn } from "@/lib/utils";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";

const PdfViewerCenter = dynamic(
  () =>
    import("@/components/pdf-viewer-center").then((mod) => mod.PdfViewerCenter),
  {
    ssr: false,
    loading: () => <PdfViewerCenterLoading />,
  },
);

function PdfViewerCenterLoading() {
  return (
    <div className="flex h-full w-full items-center justify-center rounded-[28px] border border-slate-200 bg-white shadow-[0_24px_60px_-30px_rgba(15,23,42,0.35)]">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200/50 border-t-slate-800" />
        <p className="text-sm font-medium tracking-tight text-slate-600">
          Loading workspace...
        </p>
      </div>
    </div>
  );
}

export function ReaderWorkspace() {
  const [leftMobileOpen, setLeftMobileOpen] = useState(false);
  const [chatMobileOpen, setChatMobileOpen] = useState(false);
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const {
    adjustLeftPanelWidth,
    adjustRightPanelWidth,
    gridTemplateColumns,
    leftPanelCollapsed,
    resizingTarget,
    setLeftPanelCollapsed,
    startResize,
    workspaceRef,
  } = useResizableWorkspaceLayout();
  const { projects, projectId } = useProject();
  const { viewerState } = usePdfViewer();

  const activeProject = useMemo(
    () => projects.find((project) => project.id === projectId),
    [projectId, projects],
  );
  const activeDocument = viewerState.activeDocumentId
    ? (viewerState.documents?.[viewerState.activeDocumentId] ?? null)
    : null;

  const setOverlayPortalRef = useCallback((element: HTMLDivElement | null) => {
    setOverlayPortalContainer(element);
  }, []);

  const activeProjectLabel = activeProject?.name || "Math Reader";
  const activeDocumentLabel = activeDocument?.name || "PDF Workspace";

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      <div
        ref={workspaceRef}
        data-testid="reader-workspace"
        className={cn(
          "flex h-screen w-full flex-col overflow-hidden bg-workspace-gradient text-slate-950 lg:grid",
          resizingTarget && "cursor-col-resize",
        )}
        style={{ gridTemplateColumns }}
      >
        <MobileWorkspaceHeader
          activeDocumentLabel={activeDocumentLabel}
          activeProjectLabel={activeProjectLabel}
          onOpenChat={() => setChatMobileOpen(true)}
          onOpenNavigation={() => setLeftMobileOpen(true)}
        />

        <DesktopWorkspaceShell
          center={<PdfViewerCenter />}
          chatPanel={<ChatPanel />}
          leftPanelCollapsed={leftPanelCollapsed}
          navigation={<NavigationSidebar />}
          resizingTarget={resizingTarget}
          onAdjustLeftPanelWidth={adjustLeftPanelWidth}
          onAdjustRightPanelWidth={adjustRightPanelWidth}
          onCollapseNavigation={() => setLeftPanelCollapsed(true)}
          onExpandNavigation={() => setLeftPanelCollapsed(false)}
          onStartResize={startResize}
        />

        <MobileWorkspaceSheets
          chat={<ChatPanel />}
          chatOpen={chatMobileOpen}
          navigation={
            <NavigationSidebar onNavigate={() => setLeftMobileOpen(false)} />
          }
          navigationOpen={leftMobileOpen}
          onChatOpenChange={setChatMobileOpen}
          onNavigationOpenChange={setLeftMobileOpen}
        />

        <div ref={setOverlayPortalRef} className="contents" />
      </div>
    </OverlayPortalContainerContext.Provider>
  );
}
