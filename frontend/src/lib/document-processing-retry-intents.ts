import type { DocumentRead } from "@/lib/backend-api";

export type DocumentProcessingRetryIntent =
  | { type: "resume-statements"; documentId: string }
  | { type: "restart-statements"; documentId: string }
  | { type: "retry-ocr"; documentId: string };

export function documentProcessingRetryIntentsForDocument(
  document: Pick<DocumentRead, "id" | "status">,
): DocumentProcessingRetryIntent[] {
  switch (document.status) {
    case "statement_failed":
      return [
        { type: "resume-statements", documentId: document.id },
        { type: "restart-statements", documentId: document.id },
      ];
    case "failed":
      return [{ type: "retry-ocr", documentId: document.id }];
    case "indexing_failed":
      return [];
    default:
      return [];
  }
}
