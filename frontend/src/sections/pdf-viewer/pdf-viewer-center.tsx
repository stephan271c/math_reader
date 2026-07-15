"use client";

import { useCallback } from "react";
import { FileText, PanelsTopLeft } from "lucide-react";
import { toast } from "sonner";

import { cn } from "@/lib/utils";
import { ChatAnchorOverlay } from "@/sections/pdf-viewer/pdf-chat-anchor-overlay";
import { EmbedPdfViewerHost } from "@/sections/pdf-viewer/adapter/EmbedPdfViewerHost";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfWorkspaceHydrationFailure } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "@/sections/pdf-viewer/workspace/pdf-workspace-hydration-failure-surface";

export function PdfViewerCenter() {
  const { activeProjectId: projectId } = useWorkspaceScope();
  const { currentPageByDocument, viewerState } = usePdfViewerDocument();
  const { openLocalDocument } = usePdfViewerUpload();
  const hydrationFailure = usePdfWorkspaceHydrationFailure();
  const hasOpenDocuments = viewerState.openDocumentIds.length > 0;
  const viewerInteractionDisabled =
    Boolean(hydrationFailure) || !hasOpenDocuments;

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const file = e.dataTransfer.files[0];
      if (!file) return;
      if (
        file.type !== "application/pdf" &&
        !file.name.toLowerCase().endsWith(".pdf")
      ) {
        toast.error("Only PDF files are supported.");
        return;
      }
      void openLocalDocument(file);
    },
    [openLocalDocument],
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  return (
    <div className="relative flex h-full flex-col overflow-hidden rounded-[28px] border border-slate-200 bg-white shadow-[0_24px_60px_-30px_rgba(15,23,42,0.35)]">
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
            className="pointer-events-auto absolute inset-0 z-10 flex items-center justify-center bg-[radial-gradient(circle_at_top,rgba(47,104,104,0.08),transparent_45%),linear-gradient(180deg,rgba(248,250,252,0.7),rgba(255,255,255,0.96))]"
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            <div className="max-w-md rounded-3xl border border-dashed border-slate-300 bg-white/90 px-6 py-7 text-center shadow-sm backdrop-blur">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-[#2F6868]/10 text-[#2F6868]">
                <PanelsTopLeft className="size-7" />
              </div>
              <h2 className="mt-4 text-xl font-semibold text-slate-900">
                Open a paper to start reading
              </h2>
              <p className="mt-2 text-sm leading-6 text-slate-600">
                Drop a PDF here, or use the sidebar to open project documents.
                Each open tab stays in the chat scope until you close it.
              </p>
              <div className="mt-4 flex items-center justify-center gap-2 text-xs font-medium uppercase tracking-[0.18em] text-slate-500">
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
