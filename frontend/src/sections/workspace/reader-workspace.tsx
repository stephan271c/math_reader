"use client";

import dynamic from "next/dynamic";
import { type ReactNode, useCallback, useState } from "react";

import { ChatAnnotationsProvider } from "@/sections/chat/annotations/chat-annotations";
import { useWorkspaceScope } from "./workspace-scope";
import { ChatPanel } from "@/sections/chat/chat-panel";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { ReaderWorkspaceShell } from "@/sections/workspace/reader-workspace-shell";
import { useResizableWorkspaceLayout } from "@/sections/workspace/use-resizable-workspace-layout";
import { cn } from "@/lib/utils";
import { useWorkspaceArtifact } from "./workspace-artifact-context";
import { ArtifactViewer } from "./artifact-viewer";
import { OpenDocumentTabs } from "./open-document-tabs";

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
  const { openArtifacts, selectedArtifact } = useWorkspaceArtifact();

  return (
    <ReaderWorkspaceContent
      center={
        <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden rounded-b-[28px] border border-border bg-card shadow-[0_24px_60px_-30px_var(--workspace-shadow)]">
          <OpenDocumentTabs />
          <div className="relative min-h-0 flex-1">
            {/* Keep the viewport measured while hidden so PDF page/scroll
                observers retain the reading position across artifact tabs. */}
            <div
              className={cn(
                "absolute inset-0",
                selectedArtifact && "invisible",
              )}
            >
              <PdfViewerCenter />
            </div>
            {openArtifacts.map((artifact) => (
              <div
                key={artifact.artifactId}
                hidden={selectedArtifact?.artifactId !== artifact.artifactId}
                className="h-full"
              >
                <ArtifactViewer
                  selection={artifact}
                  active={selectedArtifact?.artifactId === artifact.artifactId}
                />
              </div>
            ))}
          </div>
        </div>
      }
    />
  );
}

export function ReaderWorkspaceContent({ center }: { center: ReactNode }) {
  const { activeProjectId, threadId } = useWorkspaceScope();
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
      <ChatAnnotationsProvider
        projectId={activeProjectId ?? ""}
        threadId={threadId ?? null}
      >
        {content}
      </ChatAnnotationsProvider>
    </OverlayPortalContainerContext.Provider>
  );
}
