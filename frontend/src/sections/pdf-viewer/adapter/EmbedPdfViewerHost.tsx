"use client";

import { PDFViewer } from "@embedpdf/react-pdf-viewer";

import { embedPdfViewerConfig } from "./embedpdf-viewer-config";
import { useEmbedPdfViewerMount } from "./embedpdf-viewer-mount-context";

export function EmbedPdfViewerHost({ className }: { className?: string }) {
  const mount = useEmbedPdfViewerMount();

  return mount.enabled ? (
    <div className={className} data-testid="embedpdf-viewer-host">
      <PDFViewer
        key={mount.mountKey}
        ref={mount.viewerRef}
        className="h-full w-full"
        style={{ height: "100%", width: "100%" }}
        onReady={mount.onViewerReady}
        config={embedPdfViewerConfig}
      />
    </div>
  ) : null;
}
