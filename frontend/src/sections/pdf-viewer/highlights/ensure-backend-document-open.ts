import type { DocumentRead } from "@/lib/backend-api";
import {
  openViewerDocumentIdForBackendId,
  type ViewerDocumentBackendLookup,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { PdfAdapterUserVisibleError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

export type BackendDocumentOpenOperation = (
  document: DocumentRead,
  options?: OpenDocumentOptions,
) => Promise<void>;

export async function ensureBackendDocumentOpen(options: {
  backendDocumentId: string;
  getViewerState: () => ViewerState;
  lookup?: ViewerDocumentBackendLookup;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocuments: DocumentRead[];
}): Promise<void> {
  const {
    backendDocumentId,
    getViewerState,
    lookup = {},
    openBackendDocument,
    projectDocuments,
  } = options;

  const currentViewerDocumentId = openViewerDocumentIdForBackendId(
    getViewerState(),
    backendDocumentId,
    lookup,
  );
  if (currentViewerDocumentId) {
    return;
  }

  const document = projectDocuments.find(
    (item) => item.id === backendDocumentId,
  );
  if (!document) {
    throw new PdfAdapterUserVisibleError(
      "Document is not available in the current project.",
    );
  }

  await openBackendDocument(document);
}
