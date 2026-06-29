import type { DocumentRead } from "@/lib/backend-api";
import {
  openViewerDocumentIdForBackendId,
  type ViewerDocumentBackendLookup,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";
import type { OpenDocumentOptions } from "./types";

export type BackendDocumentOpenResult =
  | { ok: true; status: "already-open"; viewerDocumentId: string }
  | { ok: true; status: "opened"; viewerDocumentId: string }
  | { ok: false; reason: "viewer-unavailable"; message: string }
  | { ok: false; reason: "stale-project"; message: string }
  | { ok: false; reason: "pdf-fetch-failed"; message: string }
  | { ok: false; reason: "viewer-open-failed"; message: string };

export type BackendDocumentOpenOperation = (
  document: DocumentRead,
  options?: OpenDocumentOptions,
) => Promise<BackendDocumentOpenResult>;

type BackendDocumentOpenFailureResult = Extract<
  BackendDocumentOpenResult,
  { ok: false }
>;

export type EnsureBackendDocumentOpenFailureResult =
  | BackendDocumentOpenFailureResult
  | {
      ok: false;
      reason: "project-document-missing" | "viewer-document-missing";
      message: string;
    };

export type EnsureBackendDocumentOpenFailure =
  EnsureBackendDocumentOpenFailureResult["reason"];

export type EnsureBackendDocumentOpenResult =
  | { ok: true; viewerDocumentId: string }
  | EnsureBackendDocumentOpenFailureResult;

export async function ensureBackendDocumentOpen(options: {
  backendDocumentId: string;
  docManager: DocumentManagerCapability | null;
  getViewerDocuments: () => ViewerState["documents"];
  lookup?: ViewerDocumentBackendLookup;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocuments: DocumentRead[];
}): Promise<EnsureBackendDocumentOpenResult> {
  const {
    backendDocumentId,
    docManager,
    getViewerDocuments,
    lookup = {},
    openBackendDocument,
    projectDocuments,
  } = options;
  if (!docManager) {
    return {
      ok: false,
      reason: "viewer-unavailable",
      message: "PDF viewer is still initializing.",
    };
  }

  const currentViewerDocumentId = openViewerDocumentIdForBackendId(
    {
      documents: getViewerDocuments(),
      openDocumentIds: docManager.getDocumentOrder(),
    },
    backendDocumentId,
    lookup,
  );
  if (currentViewerDocumentId) {
    return { ok: true, viewerDocumentId: currentViewerDocumentId };
  }

  const document = projectDocuments.find(
    (item) => item.id === backendDocumentId,
  );
  if (!document) {
    return {
      ok: false,
      reason: "project-document-missing",
      message: "Document is not available in the current project.",
    };
  }

  const openResult = await openBackendDocument(document);
  if (!openResult.ok) {
    return openResult;
  }

  const openedViewerDocumentId = openViewerDocumentIdForBackendId(
    {
      documents: getViewerDocuments(),
      openDocumentIds: docManager.getDocumentOrder(),
    },
    backendDocumentId,
    lookup,
  );
  if (!openedViewerDocumentId) {
    return {
      ok: false,
      reason: "viewer-document-missing",
      message: "Document is not available in the PDF viewer.",
    };
  }
  return { ok: true, viewerDocumentId: openedViewerDocumentId };
}
