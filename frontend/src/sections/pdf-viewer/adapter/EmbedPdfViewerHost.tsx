"use client";

import { PDFViewer, type EmbedPdfContainer } from "@embedpdf/react-pdf-viewer";
import { useTheme } from "next-themes";
import { useCallback, useEffect, useMemo, useRef } from "react";

import { embedPdfViewerConfigForOrigin } from "./embedpdf-viewer-config";
import { useEmbedPdfViewerMount } from "./embedpdf-viewer-mount-context";
import type { PdfPageColorMode } from "./embedpdf-page-color-mode";
import { EmbedPdfColorModeController } from "./embedpdf-color-mode-controller";

export function EmbedPdfViewerHost({ className }: { className?: string }) {
  const { enabled, mountKey, onViewerReady, viewerRef } =
    useEmbedPdfViewerMount();
  const { resolvedTheme } = useTheme();
  const colorMode: PdfPageColorMode =
    resolvedTheme === "dark" ? "dark" : "light";
  const colorModeControllerRef = useRef<EmbedPdfColorModeController | null>(null);
  colorModeControllerRef.current ??= new EmbedPdfColorModeController();
  const config = useMemo(
    () => embedPdfViewerConfigForOrigin(globalThis.location?.origin, colorMode),
    [colorMode],
  );

  const syncColorMode = useCallback(
    (container: EmbedPdfContainer) => {
      colorModeControllerRef.current?.sync(container, colorMode);
    },
    [colorMode],
  );

  useEffect(() => {
    const container = viewerRef.current?.container;
    if (container) syncColorMode(container);
  }, [mountKey, syncColorMode, viewerRef]);

  useEffect(
    () => () => {
      colorModeControllerRef.current?.dispose();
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
        onInit={syncColorMode}
        onReady={onViewerReady}
        config={config}
      />
    </div>
  ) : null;
}
