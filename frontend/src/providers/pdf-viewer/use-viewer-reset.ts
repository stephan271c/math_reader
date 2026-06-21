import { useEffect, type RefObject } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { ViewportCapability } from "@embedpdf/plugin-viewport";

import type {
  AnnotationCapability,
  DocumentManagerCapability,
  ExportCapability,
} from "./embedpdf-capabilities";
import type { LocalDocumentUploadCacheEntry } from "./types";

interface UseViewerResetOptions {
  annotationRef: RefObject<AnnotationCapability | null>;
  bufferCacheRef: RefObject<Map<string, ArrayBuffer>>;
  cancelPendingSelectionRequests: () => void;
  clearAutosaveTimers: () => void;
  clearChatAnchors: () => void;
  clearHighlightState: () => void;
  clearSubscriptions: () => void;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  exportRef: RefObject<ExportCapability | null>;
  hydratedProjectRef: RefObject<string | null>;
  idMapRef: RefObject<Map<string, string>>;
  openingRef: RefObject<Set<string>>;
  projectId: string;
  resetViewerDocuments: () => void;
  scrollRef: RefObject<ScrollCapability | null>;
  setIsReady: (isReady: boolean) => void;
  setPendingSelection: (selection: null) => void;
  uploadCacheRef: RefObject<Map<string, LocalDocumentUploadCacheEntry>>;
  viewportRef: RefObject<ViewportCapability | null>;
}

export function useViewerReset({
  annotationRef,
  bufferCacheRef,
  cancelPendingSelectionRequests,
  clearAutosaveTimers,
  clearChatAnchors,
  clearHighlightState,
  clearSubscriptions,
  docManagerRef,
  exportRef,
  hydratedProjectRef,
  idMapRef,
  openingRef,
  projectId,
  resetViewerDocuments,
  scrollRef,
  setIsReady,
  setPendingSelection,
  uploadCacheRef,
  viewportRef,
}: UseViewerResetOptions) {
  useEffect(() => {
    clearSubscriptions();
    clearAutosaveTimers();
    docManagerRef.current = null;
    exportRef.current = null;
    scrollRef.current = null;
    viewportRef.current = null;
    openingRef.current.clear();
    hydratedProjectRef.current = null;
    cancelPendingSelectionRequests();
    setPendingSelection(null);
    setIsReady(false);
    annotationRef.current = null;
    clearHighlightState();
    idMapRef.current.clear();
    bufferCacheRef.current.clear();
    uploadCacheRef.current.clear();
    clearChatAnchors();
    resetViewerDocuments();
  }, [
    annotationRef,
    bufferCacheRef,
    cancelPendingSelectionRequests,
    clearAutosaveTimers,
    clearChatAnchors,
    clearHighlightState,
    clearSubscriptions,
    docManagerRef,
    exportRef,
    hydratedProjectRef,
    idMapRef,
    openingRef,
    projectId,
    resetViewerDocuments,
    scrollRef,
    setIsReady,
    setPendingSelection,
    uploadCacheRef,
    viewportRef,
  ]);
}
