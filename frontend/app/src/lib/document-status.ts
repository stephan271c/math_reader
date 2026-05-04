import { type DocumentRead } from "./backend-api";

export function isDocumentRetryableFailure(
  document: Pick<DocumentRead, "status">,
): boolean {
  return (
    document.status === "failed" ||
    document.status === "statement_failed" ||
    document.status === "indexing_failed"
  );
}

export function isDocumentProcessing(
  document: Pick<DocumentRead, "status">,
): boolean {
  return (
    document.status === "ocr_pending" ||
    document.status === "statements_pending" ||
    document.status === "indexing_pending" ||
    document.status === "chunks_pending"
  );
}

export function documentStatusLabel(status: string): string {
  switch (status) {
    case "failed":
      return "OCR failed";
    case "ocr_pending":
      return "OCR pending";
    case "ocr_ready":
      return "OCR complete";
    case "statements_pending":
      return "Extracting statements";
    case "statements_ready":
      return "Statements ready";
    case "indexing_pending":
      return "Indexing";
    case "chunks_pending":
      return "Indexing";
    case "indexed":
      return "Ready";
    case "statement_failed":
      return "Statement extraction failed";
    case "indexing_failed":
      return "Indexing failed";
    default:
      return status;
  }
}
