"use client";

import { useCallback, useEffect, useMemo } from "react";
import { createPluginRegistration } from "@embedpdf/core";
import { EmbedPDF } from "@embedpdf/core/react";
import { usePdfiumEngine } from "@embedpdf/engines/react";
import {
  DocumentContent,
  DocumentManagerPluginPackage,
} from "@embedpdf/plugin-document-manager/react";
import {
  PagePointerProvider,
  InteractionManagerPluginPackage,
} from "@embedpdf/plugin-interaction-manager/react";
import {
  AnnotationLayer,
  AnnotationPluginPackage,
  useAnnotation,
} from "@embedpdf/plugin-annotation/react";
import { ExportPluginPackage } from "@embedpdf/plugin-export/react";
import { HistoryPluginPackage } from "@embedpdf/plugin-history/react";
import { RenderLayer, RenderPluginPackage } from "@embedpdf/plugin-render/react";
import {
  Scroller,
  ScrollPluginPackage,
  useScroll,
} from "@embedpdf/plugin-scroll/react";
import {
  SelectionLayer,
  SelectionPluginPackage,
} from "@embedpdf/plugin-selection/react";
import { Viewport, ViewportPluginPackage } from "@embedpdf/plugin-viewport/react";
import {
  Circle,
  FileText,
  Highlighter,
  MessageCircle,
  MousePointer2,
  PanelsTopLeft,
  PenLine,
  Square,
  StickyNote,
  X,
} from "lucide-react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePdfViewer } from "@/providers/PdfViewer";
import { cn } from "@/lib/utils";
import type { DocumentChatAnchorRead } from "@/lib/backend-api";

type RenderPageProps = {
  width: number;
  height: number;
  pageIndex: number;
};

const annotationTools = [
  { id: null, icon: MousePointer2, label: "Pointer" },
  { id: "highlight", icon: Highlighter, label: "Highlight" },
  { id: "text", icon: StickyNote, label: "Note" },
  { id: "freeText", icon: FileText, label: "Text" },
  { id: "ink", icon: PenLine, label: "Pen" },
  { id: "square", icon: Square, label: "Rectangle" },
  { id: "circle", icon: Circle, label: "Circle" },
] as const;

function PdfTabs() {
  const { viewerState, activateDocument, closeDocument } = usePdfViewer();
  if (!viewerState.openDocumentIds.length) return null;

  return (
    <div className="flex h-10 shrink-0 items-center gap-1 border-b border-slate-200 bg-slate-50 px-2">
      {viewerState.openDocumentIds.map((documentId) => {
        const document = viewerState.documents[documentId];
        const active = viewerState.activeDocumentId === documentId;
        return (
          <button
            key={documentId}
            type="button"
            className={cn(
              "group flex h-8 min-w-0 max-w-56 items-center gap-2 rounded-md px-2 text-left text-xs font-medium text-slate-600 hover:bg-white",
              active && "bg-white text-slate-950 shadow-sm",
            )}
            onClick={() => activateDocument(documentId)}
          >
            <span className="truncate">{document?.name ?? "Untitled PDF"}</span>
            {document?.annotationSaveStatus === "saving" && (
              <span className="h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-amber-500" />
            )}
            {document?.annotationSaveStatus === "error" && (
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-red-500" />
            )}
            <span
              role="button"
              tabIndex={0}
              className="ml-auto rounded p-0.5 text-slate-400 opacity-0 hover:bg-slate-100 hover:text-slate-700 group-hover:opacity-100"
              onClick={(event) => {
                event.stopPropagation();
                void closeDocument(documentId);
              }}
            >
              <X className="size-3" />
            </span>
          </button>
        );
      })}
    </div>
  );
}

function AnnotationToolbar({ documentId }: { documentId: string }) {
  const { provides: annotationApi } = useAnnotation(documentId);

  return (
    <div className="pointer-events-auto absolute left-3 top-12 z-20 flex items-center gap-1 rounded-md border border-slate-200 bg-white/95 p-1 shadow-sm backdrop-blur">
      {annotationTools.map((tool) => {
        const Icon = tool.icon;
        return (
          <Tooltip key={tool.label}>
            <TooltipTrigger asChild>
              <button
                type="button"
                className="flex size-8 items-center justify-center rounded text-slate-600 hover:bg-slate-100 hover:text-slate-950"
                onClick={() => annotationApi?.setActiveTool(tool.id)}
              >
                <Icon className="size-4" />
              </button>
            </TooltipTrigger>
            <TooltipContent>{tool.label}</TooltipContent>
          </Tooltip>
        );
      })}
    </div>
  );
}

function firstRect(anchor: DocumentChatAnchorRead, pageIndex: number) {
  return anchor.pages
    .find((page) => page.page_index === pageIndex)
    ?.rects.at(0);
}

function ChatAnchorLayer(props: {
  documentId: string;
  pageIndex: number;
  width: number;
  height: number;
}) {
  const [, setThreadId] = useQueryState("threadId");
  const { chatAnchorsByDocument, resolveDocumentId } = usePdfViewer();
  const backendDocumentId = resolveDocumentId(props.documentId);
  const anchors = chatAnchorsByDocument[backendDocumentId] ?? [];
  const pageAnchors = anchors.filter((anchor) => firstRect(anchor, props.pageIndex));

  return (
    <div className="pointer-events-none absolute inset-0 z-10">
      {pageAnchors.map((anchor, index) => {
        const rect = firstRect(anchor, props.pageIndex);
        if (!rect) return null;
        const left = Math.max(4, Math.min(rect.x1 + 6 + (index % 3) * 18, props.width - 28));
        const top = Math.max(4, Math.min(rect.y0 + Math.floor(index / 3) * 18, props.height - 28));
        const preview = anchor.selected_text
          ? anchor.selected_text.slice(0, 80)
          : "Open conversation";

        return (
          <Tooltip key={anchor.id}>
            <TooltipTrigger asChild>
              <button
                type="button"
                className="pointer-events-auto absolute flex size-6 items-center justify-center rounded-full border border-[#2F6868]/30 bg-white text-[#2F6868] shadow-sm hover:bg-[#2F6868] hover:text-white"
                style={{ left, top }}
                onClick={() => setThreadId(anchor.thread_id)}
              >
                <MessageCircle className="size-3.5" />
              </button>
            </TooltipTrigger>
            <TooltipContent>{preview}</TooltipContent>
          </Tooltip>
        );
      })}
    </div>
  );
}

function ActivePageTracker({ documentId }: { documentId: string }) {
  const { setDocumentCurrentPage } = usePdfViewer();
  const { state } = useScroll(documentId);

  useEffect(() => {
    setDocumentCurrentPage(documentId, state.currentPage);
  }, [documentId, setDocumentCurrentPage, state.currentPage]);

  return null;
}

function ActiveDocumentViewer({ documentId }: { documentId: string }) {
  return (
    <DocumentContent documentId={documentId}>
      {({ isLoaded, isLoading, isError }) => {
        if (isLoading) {
          return (
            <div className="flex h-full items-center justify-center text-sm font-medium text-slate-500">
              Loading PDF...
            </div>
          );
        }
        if (isError || !isLoaded) {
          return (
            <div className="flex h-full items-center justify-center text-sm font-medium text-red-600">
              PDF failed to load.
            </div>
          );
        }

        return (
          <div className="relative h-full">
            <ActivePageTracker documentId={documentId} />
            <AnnotationToolbar documentId={documentId} />
            <Viewport documentId={documentId} className="h-full w-full bg-slate-100">
              <Scroller
                documentId={documentId}
                renderPage={({ width, height, pageIndex }: RenderPageProps) => (
                  <PagePointerProvider documentId={documentId} pageIndex={pageIndex}>
                    <div
                      className="relative overflow-hidden bg-white shadow-sm"
                      style={{ width, height }}
                    >
                      <RenderLayer documentId={documentId} pageIndex={pageIndex} />
                      <SelectionLayer documentId={documentId} pageIndex={pageIndex} />
                      <AnnotationLayer documentId={documentId} pageIndex={pageIndex} />
                      <ChatAnchorLayer
                        documentId={documentId}
                        pageIndex={pageIndex}
                        width={width}
                        height={height}
                      />
                    </div>
                  </PagePointerProvider>
                )}
              />
            </Viewport>
          </div>
        );
      }}
    </DocumentContent>
  );
}

export function PdfViewerCenter() {
  const { engine, isLoading } = usePdfiumEngine();
  const { viewerKey, viewerState, onViewerReady, openLocalDocument } =
    usePdfViewer();

  const plugins = useMemo(
    () => [
      createPluginRegistration(DocumentManagerPluginPackage, {
        maxDocuments: 12,
      }),
      createPluginRegistration(ViewportPluginPackage, {
        viewportGap: 18,
      }),
      createPluginRegistration(ScrollPluginPackage),
      createPluginRegistration(RenderPluginPackage),
      createPluginRegistration(InteractionManagerPluginPackage),
      createPluginRegistration(SelectionPluginPackage),
      createPluginRegistration(HistoryPluginPackage),
      createPluginRegistration(AnnotationPluginPackage, {
        annotationAuthor: "Math Reader",
        autoCommit: false,
      }),
      createPluginRegistration(ExportPluginPackage, {
        defaultFileName: "annotated-document.pdf",
      }),
    ],
    [],
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const file = e.dataTransfer.files[0];
      if (!file) return;
      if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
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
      <PdfTabs />

      <div className="relative min-h-0 flex-1">
        {isLoading || !engine ? (
          <div className="flex h-full items-center justify-center text-sm font-medium text-slate-500">
            Loading PDF engine...
          </div>
        ) : (
          <EmbedPDF
            key={viewerKey}
            engine={engine}
            plugins={plugins}
            onInitialized={async (registry) => {
              onViewerReady(registry);
            }}
          >
            {({ activeDocumentId }) =>
              activeDocumentId ? (
                <ActiveDocumentViewer documentId={activeDocumentId} />
              ) : null
            }
          </EmbedPDF>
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
