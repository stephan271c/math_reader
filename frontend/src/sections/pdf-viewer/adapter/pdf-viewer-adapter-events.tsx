"use client";

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useRef,
  type ReactNode,
} from "react";

import type { PdfAnnotationEvent, PdfSelectionChange } from "./types";

export type PdfAdapterEventBridge = {
  registerAnnotationHandler: (
    handler: (
      event: PdfAnnotationEvent,
      fallbackDocumentId?: string | null,
    ) => void,
  ) => () => void;
  registerSelectionHandler: (
    handler: (change: PdfSelectionChange) => Promise<void>,
  ) => () => void;
};

export type PdfAdapterEventBridgeRuntime = PdfAdapterEventBridge & {
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  syncPendingSelection: (change: PdfSelectionChange) => Promise<void>;
};

const noopAnnotationHandler = () => undefined;
const noopSelectionHandler = async () => undefined;

const PdfAdapterEventBridgeContext = createContext<
  PdfAdapterEventBridge | undefined
>(undefined);

export function usePdfAdapterEventBridgeRuntime(): PdfAdapterEventBridgeRuntime {
  const annotationHandlerRef = useRef<
    (
      event: PdfAnnotationEvent,
      fallbackDocumentId?: string | null,
    ) => void
  >(noopAnnotationHandler);
  const selectionHandlerRef = useRef<
    (change: PdfSelectionChange) => Promise<void>
  >(noopSelectionHandler);

  const registerAnnotationHandler = useCallback<
    PdfAdapterEventBridge["registerAnnotationHandler"]
  >((handler) => {
    annotationHandlerRef.current = handler;
    return () => {
      if (annotationHandlerRef.current === handler) {
        annotationHandlerRef.current = noopAnnotationHandler;
      }
    };
  }, []);

  const registerSelectionHandler = useCallback<
    PdfAdapterEventBridge["registerSelectionHandler"]
  >((handler) => {
    selectionHandlerRef.current = handler;
    return () => {
      if (selectionHandlerRef.current === handler) {
        selectionHandlerRef.current = noopSelectionHandler;
      }
    };
  }, []);

  const handleAnnotationEvent = useCallback(
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => {
      annotationHandlerRef.current(event, fallbackDocumentId);
    },
    [],
  );

  const syncPendingSelection = useCallback(
    (change: PdfSelectionChange) => selectionHandlerRef.current(change),
    [],
  );

  return useMemo(
    () => ({
      handleAnnotationEvent,
      registerAnnotationHandler,
      registerSelectionHandler,
      syncPendingSelection,
    }),
    [
      handleAnnotationEvent,
      registerAnnotationHandler,
      registerSelectionHandler,
      syncPendingSelection,
    ],
  );
}

export function PdfAdapterEventBridgeProvider({
  children,
  value,
}: {
  children: ReactNode;
  value: PdfAdapterEventBridge;
}) {
  return (
    <PdfAdapterEventBridgeContext.Provider value={value}>
      {children}
    </PdfAdapterEventBridgeContext.Provider>
  );
}

export function usePdfAdapterEventBridge() {
  const context = use(PdfAdapterEventBridgeContext);
  if (!context) {
    throw new Error(
      "usePdfAdapterEventBridge must be used within a PdfViewerAdapterRuntime",
    );
  }
  return context;
}
