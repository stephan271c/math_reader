"use client";

import { PDFViewer } from "@embedpdf/react-pdf-viewer";
import { useMemo } from "react";

import { embedPdfViewerConfigForOrigin } from "./embedpdf-viewer-config";
import { useEmbedPdfViewerMount } from "./embedpdf-viewer-mount-context";

export function EmbedPdfViewerHost({ className }: { className?: string }) {
  const { enabled, mountKey, onViewerReady, viewerRef } =
    useEmbedPdfViewerMount();
  const config = useMemo(
    () => embedPdfViewerConfigForOrigin(globalThis.location?.origin),
    [],
  );

  return enabled ? (
    <div className={className} data-testid="embedpdf-viewer-host">
      <PDFViewer
        key={mountKey}
        ref={viewerRef}
        className="h-full w-full"
        style={{ height: "100%", width: "100%" }}
        onReady={onViewerReady}
        config={config}
      />
    </div>
  ) : null;
}
