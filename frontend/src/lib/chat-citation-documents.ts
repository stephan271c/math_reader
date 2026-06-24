type CitationMessageLike = {
  role?: unknown;
  metadata?: {
    citation_context?: {
      current_pdf_document_id?: string | null;
    } | null;
  } | null;
};

const CITATION_DOCUMENT_ID_SEPARATOR = "\n";

export function citationDocumentIdsFromMessages(
  messages: CitationMessageLike[],
): string[] {
  return Array.from(
    new Set(
      messages.flatMap((message) => {
        if (message.role !== "assistant") return [];
        const documentId =
          message.metadata?.citation_context?.current_pdf_document_id?.trim();
        return documentId ? [documentId] : [];
      }),
    ),
  ).sort();
}

export function citationDocumentIdsKey(documentIds: string[]): string {
  return documentIds.join(CITATION_DOCUMENT_ID_SEPARATOR);
}

export function citationDocumentIdsFromKey(key: string): string[] {
  return key ? key.split(CITATION_DOCUMENT_ID_SEPARATOR) : [];
}

export function nextCitationDocumentIdsToLoad(
  documentIds: string[],
  loadedDocumentIds: ReadonlySet<string>,
  inFlightDocumentIds: ReadonlySet<string>,
): string[] {
  return documentIds.filter(
    (documentId) =>
      !loadedDocumentIds.has(documentId) &&
      !inFlightDocumentIds.has(documentId),
  );
}
