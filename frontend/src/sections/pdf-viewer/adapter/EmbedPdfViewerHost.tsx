"use client";

import { PDFViewer, type EmbedPdfContainer } from "@embedpdf/react-pdf-viewer";
import { useTheme } from "next-themes";
import { useCallback, useEffect, useMemo, useRef } from "react";

import { embedPdfViewerConfigForOrigin } from "./embedpdf-viewer-config";
import { useEmbedPdfViewerMount } from "./embedpdf-viewer-mount-context";
import type { PdfPageColorMode } from "./embedpdf-page-color-mode";
import { EmbedPdfViewerPresentation } from "./embedpdf-viewer-presentation";

export function EmbedPdfViewerHost({ className }: { className?: string }) {
  const { enabled, mountKey, onViewerReady, viewerRef } =
    useEmbedPdfViewerMount();
  const { resolvedTheme } = useTheme();
  const colorMode: PdfPageColorMode =
    resolvedTheme === "dark" ? "dark" : "light";
  const presentationRef = useRef<EmbedPdfViewerPresentation | null>(null);
  presentationRef.current ??= new EmbedPdfViewerPresentation();
  const config = useMemo(
    () => embedPdfViewerConfigForOrigin(globalThis.location?.origin, colorMode),
    [colorMode],
  );

  const syncPresentation = useCallback(
    (container: EmbedPdfContainer) => {
      presentationRef.current?.sync(container, colorMode);
    },
    [colorMode],
  );

  useEffect(() => {
    const container = viewerRef.current?.container;
    if (container) syncPresentation(container);
  }, [mountKey, syncPresentation, viewerRef]);

  useEffect(
    () => () => {
      presentationRef.current?.dispose();
    },
    [enabled, mountKey],
  );

  return enabled ? (
    <div className={className} data-testid="embedpdf-viewer-host">
      <PDFViewer
        key={mountKey}
        ref={viewerRef}
        className="h-full w-full"
        style={{ height: "100%", width: "100%" }}
        onInit={syncPresentation}
        onReady={onViewerReady}
        config={config}
      />
    </div>
  ) : null;
}
