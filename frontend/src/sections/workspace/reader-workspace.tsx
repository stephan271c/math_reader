"use client";

import dynamic from "next/dynamic";
import {
  type ReactNode,
  type RefObject,
  useCallback,
  useLayoutEffect,
  useRef,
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
  createFirstThreadWorkspaceHandoff,
  createThreadWorkspacePayloadFromViewerState,
  type FirstThreadWorkspaceHandoff,
} from "@/lib/thread-workspace-state";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  useNoThreadDraftResetBoundary,
  type NoThreadDraftResetBoundary,
} from "@/sections/workspace/no-thread-draft-reset-boundary";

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

type CaptureWorkspaceHandoff = () => FirstThreadWorkspaceHandoff | null;

type ReaderWorkspaceProps = {
  draftResetBoundary?: NoThreadDraftResetBoundary;
  provideNavigationBoundary?: boolean;
};

export function ReaderWorkspace({
  draftResetBoundary,
  provideNavigationBoundary = true,
}: ReaderWorkspaceProps = {}) {
  return (
    <ReaderWorkspaceContent
      center={<PdfViewerCenter />}
      draftResetBoundary={draftResetBoundary}
      provideNavigationBoundary={provideNavigationBoundary}
    />
  );
}

export function ReaderWorkspaceContent({
  center,
  draftResetBoundary,
  provideNavigationBoundary = true,
}: {
  center: ReactNode;
  draftResetBoundary?: NoThreadDraftResetBoundary;
  provideNavigationBoundary?: boolean;
}) {
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const captureWorkspaceHandoffRef = useRef<CaptureWorkspaceHandoff | null>(
    null,
  );
  const ownedDraftResetBoundary = useNoThreadDraftResetBoundary();
  const activeDraftResetBoundary =
    draftResetBoundary ?? ownedDraftResetBoundary;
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

  const captureWorkspaceHandoff = useCallback(
    () => captureWorkspaceHandoffRef.current?.() ?? null,
    [],
  );

  const content = (
    <>
      <WorkspaceChatCaptureBridge
        captureWorkspaceHandoffRef={captureWorkspaceHandoffRef}
      />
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
          chat={
            <ChatPanel
              captureWorkspaceHandoff={captureWorkspaceHandoff}
              noThreadDraftResetToken={
                activeDraftResetBoundary.noThreadDraftResetToken
              }
            />
          }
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
      {provideNavigationBoundary ? (
        <WorkspaceNavigationProvider
          noThreadDraftReset={activeDraftResetBoundary.noThreadDraftReset}
        >
          {content}
        </WorkspaceNavigationProvider>
      ) : (
        content
      )}
    </OverlayPortalContainerContext.Provider>
  );
}

function WorkspaceChatCaptureBridge({
  captureWorkspaceHandoffRef,
}: {
  captureWorkspaceHandoffRef: RefObject<CaptureWorkspaceHandoff | null>;
}) {
  const {
    activeProjectId,
    apiUrl,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    threadId,
  } = useWorkspaceScope();
  const pdfViewerDocument = useOptionalPdfViewerDocument();

  useLayoutEffect(() => {
    if (
      !activeProjectId ||
      threadId ||
      !pdfViewerDocument ||
      !projectDocumentsReadyForWorkspaceSync
    ) {
      captureWorkspaceHandoffRef.current = null;
      return;
    }

    captureWorkspaceHandoffRef.current = () =>
      createFirstThreadWorkspaceHandoff({
        scope: {
          apiUrl,
          projectId: activeProjectId,
          threadId: null,
        },
        payload: createThreadWorkspacePayloadFromViewerState({
          currentPageByDocument: pdfViewerDocument.currentPageByDocument,
          projectDocuments,
          viewerIdentity: pdfViewerDocument.viewerIdentity,
          viewerState: pdfViewerDocument.viewerState,
        }),
      });

    return () => {
      captureWorkspaceHandoffRef.current = null;
    };
  }, [
    activeProjectId,
    apiUrl,
    captureWorkspaceHandoffRef,
    pdfViewerDocument,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    threadId,
  ]);

  return null;
}
