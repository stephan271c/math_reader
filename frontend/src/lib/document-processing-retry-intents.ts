import type { DocumentRead } from "@/lib/backend-api";
import { documentStatusRetryCategory } from "@/lib/document-status";

export type DocumentProcessingRetryIntent =
  | { type: "resume-statements"; documentId: string }
  | { type: "restart-statements"; documentId: string }
  | { type: "retry-ocr"; documentId: string };

export function documentProcessingRetryIntentsForDocument(
  document: Pick<DocumentRead, "id" | "status">,
): DocumentProcessingRetryIntent[] {
  switch (documentStatusRetryCategory(document.status)) {
    case "statements":
      return [
        { type: "resume-statements", documentId: document.id },
        { type: "restart-statements", documentId: document.id },
      ];
    case "ocr":
      return [{ type: "retry-ocr", documentId: document.id }];
    case "indexing":
    case null:
      return [];
  }
}
