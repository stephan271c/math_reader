"use client";

import {
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
import { toast } from "sonner";

import { logApiError } from "@/lib/frontend-logger";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfAdapterAnnotation } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfAdapterEventBridge } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-events";
import { usePdfAdapterAnnotationHandlerRegistration } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-handler-registration";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerIdentityRuntime } from "@/sections/pdf-viewer/pdf-viewer-identity-runtime";
import {
  AnnotationRevisionConflictError,
  AnnotationAutosaveCoordinator,
  type AnnotationAutosaveContext,
  type AnnotationAutosaveFailure,
  type AnnotationAutosaveReadPort,
  type AnnotationAutosaveSavePort,
} from "./annotation-autosave-coordinator";
import type { AnnotationSnapshotRead } from "./annotation-snapshot";
import { assertBoundedAnnotationSnapshot } from "./annotation-snapshot";

function annotationsUrl(apiUrl: string, backendDocumentId: string): string {
  return `${apiUrl.replace(/\/$/, "")}/api/v1/documents/${encodeURIComponent(backendDocumentId)}/annotations`;
}

export class AnnotationResponseContractError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AnnotationResponseContractError";
  }
}

export function annotationRevisionFromResponse(response: Response): {
  etag: string;
  revision: number;
} {
  const etag = response.headers.get("ETag");
  const match = etag?.match(/^"(0|[1-9]\d*)"$/);
  if (!etag || !match) {
    throw new AnnotationResponseContractError(
      "Annotation response is missing a valid revision ETag.",
    );
  }
  const revision = Number(match[1]);
  if (!Number.isSafeInteger(revision)) {
    throw new AnnotationResponseContractError(
      "Annotation response revision exceeds the supported range.",
    );
  }
  return { etag, revision };
}

export function validateAnnotationNotModifiedResponse(
  response: Response,
  requestedEtag: string | undefined,
): string {
  const { etag } = annotationRevisionFromResponse(response);
  if (!requestedEtag || etag !== requestedEtag) {
    throw new AnnotationResponseContractError(
      "Annotation not-modified response does not match the requested revision.",
    );
  }
  return etag;
}

export const readAnnotations: AnnotationAutosaveReadPort = async ({
  apiUrl,
  backendDocumentId,
  etag,
  signal,
}) => {
  const response = await fetch(annotationsUrl(apiUrl, backendDocumentId), {
    headers: etag ? { "If-None-Match": etag } : undefined,
    method: "GET",
    signal,
  });
  if (response.status === 304) {
    return {
      etag: validateAnnotationNotModifiedResponse(response, etag),
      status: "not-modified",
    };
  }
  if (!response.ok)
    throw new Error(`Annotation request failed (${response.status}).`);
  const value = (await response.json()) as AnnotationSnapshotRead;
  assertBoundedAnnotationSnapshot(value.snapshot);
  const responseRevision = annotationRevisionFromResponse(response);
  if (responseRevision.revision !== value.revision) {
    throw new AnnotationResponseContractError(
      "Annotation response body and ETag revisions disagree.",
    );
  }
  return {
    etag: responseRevision.etag,
    status: "ok",
    value,
  };
};

export const saveAnnotations: AnnotationAutosaveSavePort = async ({
  apiUrl,
  backendDocumentId,
  expectedRevision,
  signal,
  snapshot,
}) => {
  const response = await fetch(annotationsUrl(apiUrl, backendDocumentId), {
    body: JSON.stringify({ expected_revision: expectedRevision, snapshot }),
    headers: { "Content-Type": "application/json" },
    method: "PUT",
    signal,
  });
  if (response.status === 409) {
    const payload = (await response.json().catch(() => null)) as {
      error?: { code?: string; details?: { current_revision?: unknown } };
    } | null;
    if (payload?.error?.code !== "document_annotation_revision_conflict") {
      throw new Error("Annotation save returned an unexpected conflict.");
    }
    const current = payload.error.details?.current_revision;
    throw new AnnotationRevisionConflictError(
      typeof current === "number" ? current : null,
      expectedRevision,
    );
  }
  if (!response.ok)
    throw new Error(`Annotation save failed (${response.status}).`);
  return annotationRevisionFromResponse(response);
};

export function reportAnnotationAutosaveFailure({
  error,
  type,
}: AnnotationAutosaveFailure): void {
  const message =
    error instanceof Error ? error.message : "Annotation save failed.";
  if (type === "hydration-failed") {
    logApiError("Failed to load document annotations", error);
    toast.error("Annotation load failed", { description: message });
    return;
  }
  if (type === "revision-conflict") {
    logApiError("Document annotation revision conflict", error);
    toast.warning("Annotations changed elsewhere", {
      description: "The latest saved annotations were reloaded.",
    });
    return;
  }
  logApiError("Failed to save document annotations", error);
  toast.error("Annotation save failed", { description: message });
}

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
