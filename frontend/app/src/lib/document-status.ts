import { type DocumentRead } from "./backend-api";

export function isDocumentOcrFailed(
  document: Pick<DocumentRead, "status">,
): boolean {
  return document.status === "failed";
}

export function isDocumentProcessing(
  document: Pick<DocumentRead, "status">,
): boolean {
  return (
    document.status === "ocr_pending" || document.status === "chunks_pending"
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
    case "chunks_pending":
      return "Indexing";
    case "indexed":
      return "Ready";
    default:
      return status;
  }
}
