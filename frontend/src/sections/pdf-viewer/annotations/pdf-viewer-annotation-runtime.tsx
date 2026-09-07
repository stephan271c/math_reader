"use client";

import {
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";

import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfAdapterAnnotation } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterAnnotationHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
import {
  AnnotationAutosaveCoordinator,
  type AnnotationAutosaveContext,
} from "./annotation-autosave-coordinator";

import {
  readAnnotations,
  saveAnnotations,
  reportAnnotationAutosaveFailure,
} from "./annotation-autosave-transport";

export function PdfViewerAnnotationRuntime() {
  const { apiUrl } = useWorkspaceScope();
  const pdfAdapter = usePdfAdapterAnnotation();
  const eventBridge = usePdfAdapterEventBridge();
  const documentFacade = usePdfViewerDocument();
  const viewerIdentity = usePdfViewerIdentityRuntime();
  const coordinatorRef = useRef<AnnotationAutosaveCoordinator | null>(null);
  const autosaveContext = useMemo<AnnotationAutosaveContext>(
    () => ({
      annotationAutosavePort: pdfAdapter.annotationAutosavePort,
      transportApiUrl: apiUrl,
      viewerIdentity,
    }),
    [apiUrl, pdfAdapter.annotationAutosavePort, viewerIdentity],
  );
  const createCoordinator = useEffectEvent(
    () =>
      new AnnotationAutosaveCoordinator({
        context: autosaveContext,
        initialOpenDocumentIds: documentFacade.viewerState.openDocumentIds,
        readAnnotations,
        reportFailure: reportAnnotationAutosaveFailure,
        saveAnnotations,
      }),
  );
  const handleAnnotationEvent = useCallback(
    (
      ...args: Parameters<
        AnnotationAutosaveCoordinator["handleAnnotationEvent"]
      >
    ) => coordinatorRef.current?.handleAnnotationEvent(...args),
    [],
  );
  const flushDocument = useCallback(
    (viewerDocumentId: string) =>
      coordinatorRef.current?.flushDocument(viewerDocumentId) ??
      Promise.resolve(),
    [],
  );

  useLayoutEffect(() => {
    const coordinator = createCoordinator();
    coordinatorRef.current = coordinator;
    return () => {
      if (coordinatorRef.current === coordinator) coordinatorRef.current = null;
      coordinator.dispose();
    };
  }, []);
  useLayoutEffect(() => {
    coordinatorRef.current?.reconcileContext(autosaveContext);
  }, [autosaveContext]);
  useLayoutEffect(
    () => pdfAdapter.annotationAutosavePort.registerFlushHandler(flushDocument),
    [flushDocument, pdfAdapter.annotationAutosavePort],
  );
  useEffect(() => {
    coordinatorRef.current?.reconcileOpenDocuments(
      documentFacade.viewerState.openDocumentIds,
    );
  }, [documentFacade.viewerState.openDocumentIds]);
  usePdfAdapterAnnotationHandlerRegistration(
    eventBridge.registerAnnotationHandler,
    handleAnnotationEvent,
  );

  return null;
}
