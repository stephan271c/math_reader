import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { PdfAdapterUserVisibleError } from "@/sections/pdf-viewer/adapter/pdf-adapter-errors";
import type { OpenDocumentOptions } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

export type BackendDocumentOpenOperation = (
  document: ProjectDocumentSummaryRead,
  options?: OpenDocumentOptions,
) => Promise<void>;

export async function ensureBackendDocumentOpen(options: {
  backendDocumentId: string;
  isBackendDocumentOpen: (backendDocumentId: string) => boolean;
  openBackendDocument: BackendDocumentOpenOperation;
  projectDocuments: ProjectDocumentSummaryRead[];
}): Promise<void> {
  const {
    backendDocumentId,
    isBackendDocumentOpen,
    openBackendDocument,
    projectDocuments,
  } = options;

  if (isBackendDocumentOpen(backendDocumentId)) {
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

  // The focus reservation owns activation after the asynchronous open settles.
  await openBackendDocument(document, { autoActivate: false });
}
