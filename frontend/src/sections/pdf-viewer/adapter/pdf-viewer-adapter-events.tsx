"use client";

import { createContext, use, useCallback, useMemo, useRef } from "react";

import type { PdfAnnotationEvent, PdfSelectionEvent } from "./types";

export type PdfAdapterEventBridge = {
  registerAnnotationHandler: (
    handler: (
      event: PdfAnnotationEvent,
      fallbackDocumentId?: string | null,
    ) => void,
  ) => () => void;
  registerSelectionEventHandler: (
    handler: (event: PdfSelectionEvent) => void,
  ) => () => void;
};

export type PdfAdapterEventBridgeRuntime = PdfAdapterEventBridge & {
  handleAnnotationEvent: (
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
  handleSelectionEvent: (event: PdfSelectionEvent) => void;
};

const noopAnnotationHandler = () => undefined;
const noopSelectionEventHandler = () => undefined;

export const PdfAdapterEventBridgeContext = createContext<
  PdfAdapterEventBridge | undefined
>(undefined);

export function usePdfAdapterEventBridgeRuntime(): PdfAdapterEventBridgeRuntime {
  const annotationHandlerRef = useRef<
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => void
  >(noopAnnotationHandler);
  const selectionEventHandlerRef = useRef<(event: PdfSelectionEvent) => void>(
    noopSelectionEventHandler,
  );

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

  const registerSelectionEventHandler = useCallback<
    PdfAdapterEventBridge["registerSelectionEventHandler"]
  >((handler) => {
    selectionEventHandlerRef.current = handler;
    return () => {
      if (selectionEventHandlerRef.current === handler) {
        selectionEventHandlerRef.current = noopSelectionEventHandler;
      }
    };
  }, []);

  const handleAnnotationEvent = useCallback(
    (event: PdfAnnotationEvent, fallbackDocumentId?: string | null) => {
      annotationHandlerRef.current(event, fallbackDocumentId);
    },
    [],
  );

  const handleSelectionEvent = useCallback(
    (event: PdfSelectionEvent) => selectionEventHandlerRef.current(event),
    [],
  );

  return useMemo(
    () => ({
      handleAnnotationEvent,
      handleSelectionEvent,
      registerAnnotationHandler,
      registerSelectionEventHandler,
    }),
    [
      handleAnnotationEvent,
      handleSelectionEvent,
      registerAnnotationHandler,
      registerSelectionEventHandler,
    ],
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
