"use client";

import { PDFViewer } from "@embedpdf/react-pdf-viewer";

import { embedPdfViewerConfig } from "./embedpdf-viewer-config";
import { useEmbedPdfViewerMount } from "./embedpdf-viewer-mount-context";

export function EmbedPdfViewerHost({ className }: { className?: string }) {
  const { mountKey, onViewerReady, viewerRef } = useEmbedPdfViewerMount();

  return (
    <PDFViewer
      key={mountKey}
      ref={viewerRef}
      className={className}
      style={{ height: "100%", width: "100%" }}
      onReady={onViewerReady}
      config={embedPdfViewerConfig}
    />
  );
}
