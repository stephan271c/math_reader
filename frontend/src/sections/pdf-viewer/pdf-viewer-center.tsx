"use client";

import { useCallback, useEffect } from "react";
import { FileText, PanelsTopLeft } from "lucide-react";
import { toast } from "sonner";

import { ChatAnchorOverlay } from "@/sections/pdf-viewer/pdf-chat-anchor-overlay";
import { EmbedPdfViewerHost } from "@/sections/pdf-viewer/adapter/EmbedPdfViewerHost";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { useProject } from "@/providers/Project";

export function PdfViewerCenter() {
  const { projectId } = useProject();
  const { currentPageByDocument, setDocumentCurrentPage, viewerState } =
    usePdfViewerDocument();
  const { openLocalDocument } = usePdfViewerUpload();

  useEffect(() => {
    if (process.env.NEXT_PUBLIC_E2E !== "1") return;

    const testWindow = window as typeof window & {
      __mathReaderSetDocumentPage?: (
        documentId: string,
        pageNumber: number,
      ) => void;
    };
    testWindow.__mathReaderSetDocumentPage = setDocumentCurrentPage;

    return () => {
      delete testWindow.__mathReaderSetDocumentPage;
    };
  }, [setDocumentCurrentPage]);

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
      <div className="relative min-h-0 flex-1">
        <EmbedPdfViewerHost className="h-full w-full" />
        <ChatAnchorOverlay />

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

        {viewerState.openDocumentIds.length === 0 && (
          <div
            className="pointer-events-auto absolute inset-0 flex items-center justify-center bg-[radial-gradient(circle_at_top,rgba(47,104,104,0.08),transparent_45%),linear-gradient(180deg,rgba(248,250,252,0.7),rgba(255,255,255,0.96))]"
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
        )}
      </div>
    </div>
  );
}
