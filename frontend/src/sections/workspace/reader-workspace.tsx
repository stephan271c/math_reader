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
import type { StartNewChatOptions } from "@/sections/chat/hooks/use-chat-actions";
import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { ReaderWorkspaceShell } from "@/sections/workspace/reader-workspace-shell";
import { useResizableWorkspaceLayout } from "@/sections/workspace/use-resizable-workspace-layout";
import { useActiveProject } from "@/hooks/use-active-project";
import { useChatThread, useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import { cn } from "@/lib/utils";
import { useOptionalPdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { createWorkspacePreferencesFromViewerState } from "@/sections/pdf-viewer/workspace/use-workspace-persistence";

const PdfViewerCenter = dynamic(
  () =>
    import("@/sections/pdf-viewer/pdf-viewer-center").then((mod) => mod.PdfViewerCenter),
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

type StartNewChatCommand = (options?: StartNewChatOptions) => void;
type CaptureWorkspaceState = () => ChatThreadWorkspaceStateUpdateForApi | null;

export function ReaderWorkspace() {
  return <ReaderWorkspaceContent center={<PdfViewerCenter />} />;
}

export function ReaderWorkspaceContent({
  center,
}: {
  center: ReactNode;
}) {
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const [startNewChatCommand, setStartNewChatCommand] =
    useState<StartNewChatCommand | null>(null);
  const captureWorkspaceStateRef = useRef<CaptureWorkspaceState | null>(null);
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

  const handleStartNewChatCommandChange = useCallback(
    (command: StartNewChatCommand | null) => {
      setStartNewChatCommand(() => command);
    },
    [],
  );
  const captureWorkspaceState = useCallback(
    () => captureWorkspaceStateRef.current?.() ?? null,
    [],
  );

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      <WorkspaceChatCaptureBridge
        captureWorkspaceStateRef={captureWorkspaceStateRef}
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
              captureWorkspaceState={captureWorkspaceState}
              onStartNewChatCommandChange={handleStartNewChatCommandChange}
            />
          }
          leftPanelCollapsed={leftPanelCollapsed}
          navigation={<NavigationSidebar onNewThread={startNewChatCommand} />}
          resizingTarget={resizingTarget}
          onAdjustLeftPanelWidth={adjustLeftPanelWidth}
          onAdjustRightPanelWidth={adjustRightPanelWidth}
          onCollapseNavigation={() => setLeftPanelCollapsed(true)}
          onExpandNavigation={() => setLeftPanelCollapsed(false)}
          onStartResize={startResize}
        />

        <div ref={setOverlayPortalRef} className="contents" />
      </div>
    </OverlayPortalContainerContext.Provider>
  );
}

function WorkspaceChatCaptureBridge({
  captureWorkspaceStateRef,
}: {
  captureWorkspaceStateRef: RefObject<CaptureWorkspaceState | null>;
}) {
  const { activeProjectId, apiUrl } = useActiveProject();
  const { threadId } = useWorkspaceRouteState();
  const selectedThreadQuery = useChatThread(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const projectId = selectedThreadQuery.data?.project_id ?? activeProjectId;
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const pdfViewerDocument = useOptionalPdfViewerDocument();

  useLayoutEffect(() => {
    if (!pdfViewerDocument) {
      captureWorkspaceStateRef.current = null;
      return;
    }

    captureWorkspaceStateRef.current = () =>
      createWorkspacePreferencesFromViewerState({
        currentPageByDocument: pdfViewerDocument.currentPageByDocument,
        projectDocuments,
        viewerIdentity: pdfViewerDocument.viewerIdentity,
        viewerState: pdfViewerDocument.viewerState,
      });

    return () => {
      captureWorkspaceStateRef.current = null;
    };
  }, [captureWorkspaceStateRef, pdfViewerDocument, projectDocuments]);

  return null;
}
