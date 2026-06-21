"use client";

import { useCallback, useEffect, useState } from "react";
import { PDFViewer, type PDFViewerConfig } from "@embedpdf/react-pdf-viewer";
import { FileText, PanelsTopLeft } from "lucide-react";
import { toast } from "sonner";

import { DocumentUploadTitleDialog } from "@/components/document-upload";
import { ChatAnchorOverlay } from "@/components/pdf-chat-anchor-overlay";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";

const viewerConfig: PDFViewerConfig = {
  tabBar: "multiple",
  theme: {
    preference: "system",
    light: {
      accent: {
        primary: "#2F6868",
        primaryHover: "#275858",
        primaryActive: "#214a4a",
        primaryLight: "#dfeeee",
        primaryForeground: "#ffffff",
      },
    },
    dark: {
      accent: {
        primary: "#73b3b1",
        primaryHover: "#5ca3a0",
        primaryActive: "#4a8f8c",
        primaryLight: "#173334",
        primaryForeground: "#071314",
      },
    },
  },
  documentManager: {
    maxDocuments: 12,
  },
  annotations: {
    annotationAuthor: "Math Reader",
    autoCommit: false,
  },
  export: {
    defaultFileName: "annotated-document.pdf",
  },
};

export function PdfViewerCenter() {
  const [pendingDroppedFile, setPendingDroppedFile] = useState<File | null>(
    null,
  );
  const [titleDialogOpen, setTitleDialogOpen] = useState(false);
  const { projectId } = useProject();
  const {
    currentPageByDocument,
    setDocumentCurrentPage,
    viewerKey,
    viewerRef,
    viewerState,
    onViewerReady,
    openLocalDocument,
  } = usePdfViewer();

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
      setPendingDroppedFile(file);
      setTitleDialogOpen(true);
    },
    [],
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  return (
    <div className="relative flex h-full flex-col overflow-hidden rounded-[28px] border border-slate-200 bg-white shadow-[0_24px_60px_-30px_rgba(15,23,42,0.35)]">
      <div className="relative min-h-0 flex-1">
        <PDFViewer
          key={viewerKey}
          ref={viewerRef}
          className="h-full w-full"
          style={{ height: "100%", width: "100%" }}
          onReady={onViewerReady}
          config={viewerConfig}
        />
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
      <DocumentUploadTitleDialog
        file={pendingDroppedFile}
        open={titleDialogOpen}
        onConfirm={(request) => {
          void openLocalDocument(request);
        }}
        onOpenChange={(open) => {
          setTitleDialogOpen(open);
          if (!open) setPendingDroppedFile(null);
        }}
      />
    </div>
  );
}
