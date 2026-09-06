"use client";

import dynamic from "next/dynamic";
import { type ReactNode, useCallback, useState } from "react";

import { ChatPanel } from "@/sections/chat/chat-panel";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { ReaderWorkspaceShell } from "@/sections/workspace/reader-workspace-shell";
import { useResizableWorkspaceLayout } from "@/sections/workspace/use-resizable-workspace-layout";
import { cn } from "@/lib/utils";

const PdfViewerCenter = dynamic(
  () =>
    import("@/sections/pdf-viewer/pdf-viewer-center").then(
      (mod) => mod.PdfViewerCenter,
    ),
  {
    ssr: false,
    loading: () => <PdfViewerCenterLoading />,
  },
);

function PdfViewerCenterLoading() {
  return (
    <div className="flex h-full w-full items-center justify-center rounded-b-[28px] border border-border bg-card shadow-[0_24px_60px_-30px_var(--workspace-shadow)]">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-border/50 border-t-foreground" />
        <p className="text-sm font-medium tracking-tight text-muted-foreground">
          Loading workspace…
        </p>
      </div>
    </div>
  );
}

export function ReaderWorkspace() {
  return <ReaderWorkspaceContent center={<PdfViewerCenter />} />;
}

export function ReaderWorkspaceContent({ center }: { center: ReactNode }) {
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const {
    adjustLeftPanelWidth,
    adjustRightPanelWidth,
    leftPanelCollapsed,
    resizingTarget,
    setLeftPanelCollapsed,
    startResize,
    workspaceRef,
    workspaceStyle,
  } = useResizableWorkspaceLayout();

  const setOverlayPortalRef = useCallback((element: HTMLDivElement | null) => {
    setOverlayPortalContainer(element);
  }, []);

  const content = (
    <>
      <div
        ref={workspaceRef}
        data-testid="reader-workspace"
        className={cn(
          "grid h-screen w-full overflow-hidden bg-workspace-gradient text-foreground",
          resizingTarget && "cursor-col-resize",
        )}
        style={workspaceStyle}
      >
        <ReaderWorkspaceShell
          center={center}
          chat={<ChatPanel />}
          leftPanelCollapsed={leftPanelCollapsed}
          navigation={
            <NavigationSidebar onCollapse={() => setLeftPanelCollapsed(true)} />
          }
          resizingTarget={resizingTarget}
          onAdjustLeftPanelWidth={adjustLeftPanelWidth}
          onAdjustRightPanelWidth={adjustRightPanelWidth}
          onExpandNavigation={() => setLeftPanelCollapsed(false)}
          onStartResize={startResize}
        />

        <div ref={setOverlayPortalRef} className="contents" />
      </div>
    </>
  );

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      {content}
    </OverlayPortalContainerContext.Provider>
  );
}
