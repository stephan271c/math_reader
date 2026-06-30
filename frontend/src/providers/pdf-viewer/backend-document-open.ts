import type { DocumentRead } from "@/lib/backend-api";
import {
  openViewerDocumentIdForBackendId,
  type ViewerDocumentBackendLookup,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { OpenDocumentOptions } from "./types";

export class PdfAdapterUserVisibleError extends Error {
  readonly title: string;
  readonly description?: string;

  constructor(title: string, description?: string) {
    super(description ?? title);
    this.name = "PdfAdapterUserVisibleError";
    this.title = title;
    this.description = description;
  }
}

export function pdfViewerUnavailableError(): PdfAdapterUserVisibleError {
  return new PdfAdapterUserVisibleError("PDF viewer is still initializing.");
}

export function pdfOpenFailedError(
  message: string,
): PdfAdapterUserVisibleError {
  return new PdfAdapterUserVisibleError("Failed to open PDF", message);
}

export function isPdfAdapterUserVisibleError(
  error: unknown,
): error is PdfAdapterUserVisibleError {
  return error instanceof PdfAdapterUserVisibleError;
}

export function toastablePdfAdapterError(error: unknown): {
  title: string;
  description?: string;
} {
  if (isPdfAdapterUserVisibleError(error)) {
    return {
      title: error.title,
      description: error.description,
    };
  }
  return {
    title: "Failed to open PDF",
    description:
      error instanceof Error ? error.message : "Unable to open the PDF.",
  };
}

export type BackendDocumentOpenOperation = (
  document: DocumentRead,
  options?: OpenDocumentOptions,
) => Promise<string | null>;

export async function ensureBackendDocumentOpen(options: {
  backendDocumentId: string;
  getViewerState: () => ViewerState;
  lookup?: ViewerDocumentBackendLookup;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocuments: DocumentRead[];
}): Promise<string | null> {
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
    return currentViewerDocumentId;
  }

  const document = projectDocuments.find(
    (item) => item.id === backendDocumentId,
  );
  if (!document) {
    throw new PdfAdapterUserVisibleError(
      "Document is not available in the current project.",
    );
  }

  const openedViewerDocumentId = await openBackendDocument(document);
  if (openedViewerDocumentId === null) {
    return null;
  }

  const visibleViewerDocumentId = openViewerDocumentIdForBackendId(
    getViewerState(),
    backendDocumentId,
    lookup,
  );
  if (!visibleViewerDocumentId) {
    throw new PdfAdapterUserVisibleError(
      "Document is not available in the PDF viewer.",
    );
  }
  return visibleViewerDocumentId;
}
