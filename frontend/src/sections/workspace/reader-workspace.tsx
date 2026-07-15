"use client";

import dynamic from "next/dynamic";
import {
  type ReactNode,
  type RefObject,
  useCallback,
  useLayoutEffect,
  useState,
} from "react";

import { ChatPanel } from "@/sections/chat/chat-panel";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { ReaderWorkspaceShell } from "@/sections/workspace/reader-workspace-shell";
import { useResizableWorkspaceLayout } from "@/sections/workspace/use-resizable-workspace-layout";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { cn } from "@/lib/utils";
import { useOptionalPdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import {
  createThreadWorkspaceCapture,
  createThreadWorkspacePayloadFromViewerState,
  type ThreadWorkspaceCapture,
} from "@/lib/workspace/thread-state";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { usePdfWorkspaceHydratedScopeKey } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-readiness-context";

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

type CaptureWorkspace = () => ThreadWorkspaceCapture | null;

export function ReaderWorkspace() {
  return <ReaderWorkspaceContent center={<PdfViewerCenter />} />;
}

export function ReaderWorkspaceContent({ center }: { center: ReactNode }) {
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const captureWorkspaceRef = useWorkspaceCaptureRef();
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
      <WorkspaceChatCaptureBridge captureWorkspaceRef={captureWorkspaceRef} />
      <div
        ref={workspaceRef}
        data-testid="reader-workspace"
        className={cn(
          "grid h-screen w-full overflow-hidden bg-workspace-gradient text-slate-950",
          resizingTarget && "cursor-col-resize",
        )}
        style={workspaceStyle}
      >
        <ReaderWorkspaceShell
          center={center}
          chat={<ChatPanel />}
          leftPanelCollapsed={leftPanelCollapsed}
          navigation={<NavigationSidebar />}
          resizingTarget={resizingTarget}
          onAdjustLeftPanelWidth={adjustLeftPanelWidth}
          onAdjustRightPanelWidth={adjustRightPanelWidth}
          onCollapseNavigation={() => setLeftPanelCollapsed(true)}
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

export function WorkspaceChatCaptureBridge({
  captureWorkspaceRef,
}: {
  captureWorkspaceRef: RefObject<CaptureWorkspace | null>;
}) {
  const {
    activeProjectId,
    apiUrl,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    threadId,
  } = useWorkspaceScope();
  const pdfViewerDocument = useOptionalPdfViewerDocument();
  const hydratedScopeKey = usePdfWorkspaceHydratedScopeKey();
  const visibleScopeKey = `${apiUrl}:${activeProjectId}:${threadId ?? ""}`;

  useLayoutEffect(() => {
    if (
      !activeProjectId ||
      !pdfViewerDocument ||
      !projectDocumentsReadyForWorkspaceSync ||
      hydratedScopeKey !== visibleScopeKey
    ) {
      captureWorkspaceRef.current = null;
      return;
    }

    const captureWorkspace: CaptureWorkspace = () => {
      const viewerSnapshot = pdfViewerDocument.getViewerSnapshot();
      return createThreadWorkspaceCapture({
        scope: {
          apiUrl,
          projectId: activeProjectId,
          threadId,
        },
        payload: createThreadWorkspacePayloadFromViewerState({
          currentPageByDocument: viewerSnapshot.currentPageByDocument,
          projectDocuments,
          viewerIdentity: pdfViewerDocument.viewerIdentity,
          viewerState: viewerSnapshot.viewerState,
        }),
      });
    };
    captureWorkspaceRef.current = captureWorkspace;

    return () => {
      if (captureWorkspaceRef.current === captureWorkspace) {
        captureWorkspaceRef.current = null;
      }
    };
  }, [
    activeProjectId,
    apiUrl,
    captureWorkspaceRef,
    hydratedScopeKey,
    pdfViewerDocument,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    threadId,
    visibleScopeKey,
  ]);

  return null;
}
