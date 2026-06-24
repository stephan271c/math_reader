import type { DocumentRead } from "@/lib/backend-api";
import {
  openViewerDocumentIdForBackendId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { DocumentManagerCapability } from "./embedpdf-capabilities";

export type EnsureBackendDocumentOpenFailure =
  | "viewer-unavailable"
  | "project-document-missing"
  | "viewer-document-missing";

export type EnsureBackendDocumentOpenResult =
  | { ok: true; viewerDocumentId: string }
  | { ok: false; reason: EnsureBackendDocumentOpenFailure };

export async function ensureBackendDocumentOpen(options: {
  backendDocumentId: string;
  docManager: DocumentManagerCapability | null;
  getViewerDocuments: () => ViewerState["documents"];
  openDocument: (document: DocumentRead) => Promise<void>;
  projectDocuments: DocumentRead[];
}): Promise<EnsureBackendDocumentOpenResult> {
  const {
    backendDocumentId,
    docManager,
    getViewerDocuments,
    openDocument,
    projectDocuments,
  } = options;
  if (!docManager) {
    return { ok: false, reason: "viewer-unavailable" };
  }

  const currentViewerDocumentId = openViewerDocumentIdForBackendId(
    {
      documents: getViewerDocuments(),
      openDocumentIds: docManager.getDocumentOrder(),
    },
    backendDocumentId,
  );
  if (currentViewerDocumentId) {
    return { ok: true, viewerDocumentId: currentViewerDocumentId };
  }

  const document = projectDocuments.find((item) => item.id === backendDocumentId);
  if (!document) {
    return { ok: false, reason: "project-document-missing" };
  }

  await openDocument(document);

  const openedViewerDocumentId = openViewerDocumentIdForBackendId(
    {
      documents: getViewerDocuments(),
      openDocumentIds: docManager.getDocumentOrder(),
    },
    backendDocumentId,
  );
  if (!openedViewerDocumentId) {
    return { ok: false, reason: "viewer-document-missing" };
  }
  return { ok: true, viewerDocumentId: openedViewerDocumentId };
}
