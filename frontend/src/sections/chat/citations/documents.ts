type CitationMessageLike = {
  role?: unknown;
  metadata?: {
    citation_context?: {
      current_pdf_document_id?: string | null;
    } | null;
  } | null;
};

export function citationDocumentIdsFromMessages(
  messages: CitationMessageLike[],
): string[] {
  const documentIds = new Set<string>();
  for (const message of messages) {
    if (message.role !== "assistant") continue;
    const documentId =
      message.metadata?.citation_context?.current_pdf_document_id?.trim();
    if (documentId) documentIds.add(documentId);
  }
  return [...documentIds].sort();
}
