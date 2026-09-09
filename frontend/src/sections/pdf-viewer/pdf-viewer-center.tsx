"use client";

import { FileText, PanelsTopLeft } from "lucide-react";

import { cn } from "@/lib/utils";
import { ChatAnchorOverlay } from "@/sections/pdf-viewer/pdf-chat-anchor-overlay";
import { EmbedPdfViewerHost } from "@/sections/pdf-viewer/adapter/EmbedPdfViewerHost";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfWorkspaceHydrationFailure } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-failure-surface";
import { AddToContextOverlay } from "@/sections/pdf-viewer/selection/add-to-context-overlay";
import { PendingPdfCommentMarkers } from "@/sections/chat/attachments/pdf-attachments";
import { OpenDocumentTabs } from "./open-document-tabs";

export function PdfViewerCenter() {
  const { activeProjectId: projectId } = useWorkspaceScope();
  const { currentPageByDocument, viewerState } = usePdfViewerDocument();
  const { importLocalDocument } = usePdfViewerUpload();
  const hydrationFailure = usePdfWorkspaceHydrationFailure();
  const hasOpenDocuments = viewerState.openDocumentIds.length > 0;
  const viewerInteractionDisabled =
    Boolean(hydrationFailure) || !hasOpenDocuments;

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const file = e.dataTransfer.files[0];
    if (!file) return;
    void importLocalDocument(file);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  return (
    <div className="relative flex h-full flex-col overflow-hidden rounded-b-[28px] border border-border bg-card shadow-[0_24px_60px_-30px_var(--workspace-shadow)]">
      <OpenDocumentTabs />
      <div className="isolate relative min-h-0 flex-1">
        <div
          aria-hidden={viewerInteractionDisabled ? "true" : undefined}
          className={cn(
            "relative z-0 h-full w-full",
            viewerInteractionDisabled && "pointer-events-none",
            !hasOpenDocuments && "opacity-0",
          )}
          data-testid="pdf-viewer-interaction-layer"
          inert={viewerInteractionDisabled ? true : undefined}
        >
          <EmbedPdfViewerHost className="h-full w-full" />
          <ChatAnchorOverlay />
          <AddToContextOverlay />
          <PendingPdfCommentMarkers />
        </div>

        {process.env.NEXT_PUBLIC_E2E === "1" && (
          <output
            data-testid="workspace-probe"
            hidden
            aria-hidden="true"
            data-project-id={projectId}
            data-open-document-ids={viewerState.openDocumentIds.join(",")}
            data-active-document-id={viewerState.activeDocumentId ?? ""}
            data-current-pages={JSON.stringify(currentPageByDocument)}
          />
        )}

        {hydrationFailure ? (
          <PdfWorkspaceHydrationFailureSurface failure={hydrationFailure} />
        ) : !hasOpenDocuments ? (
          <div
            className="bg-pdf-empty-surface pointer-events-auto absolute inset-0 z-10 flex items-center justify-center"
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            <div className="max-w-md rounded-3xl border border-dashed border-border bg-panel px-6 py-7 text-center shadow-sm backdrop-blur">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-brand/10 text-brand">
                <PanelsTopLeft className="size-7" />
              </div>
              <h2 className="mt-4 text-xl font-semibold text-foreground">
                Open a paper to start reading
              </h2>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">
                Drop a PDF here, or use the sidebar to open project documents.
                Each open tab stays in the chat scope until you close it.
              </p>
              <div className="mt-4 flex items-center justify-center gap-2 text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground">
                <FileText className="size-4" />
                Multi-document reader
              </div>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
