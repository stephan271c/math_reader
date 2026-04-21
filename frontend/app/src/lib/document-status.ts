import { type DocumentRead } from "./backend-api";

export function isDocumentOcrFailed(
  document: Pick<DocumentRead, "status">,
): boolean {
  return document.status === "failed";
}

export function documentStatusLabel(status: string): string {
  if (status === "failed") {
    return "OCR failed";
  }
  return status;
}
