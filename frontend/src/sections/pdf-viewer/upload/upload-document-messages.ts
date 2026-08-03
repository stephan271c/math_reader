import { toast } from "sonner";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";

export function uploadFinishedToastForDocument(
  fileName: string,
  document: { status?: string | null },
): { description: string; level: "success" | "warning"; title: string } {
  switch (document.status) {
    case "failed":
      return {
        level: "warning",
        title: "PDF saved, OCR could not be queued",
        description: `${fileName} is synced to the project. Retry OCR from the document list.`,
      };
    case "statement_failed":
      return {
        level: "warning",
        title: "PDF saved, statement extraction failed",
        description: `${fileName} is synced to the project. Resume extraction from the document list.`,
      };
    case "indexing_failed":
      return {
        level: "warning",
        title: "PDF saved, indexing failed",
        description: `${fileName} is synced to the project, but indexing did not finish.`,
      };
    case "uploaded":
    case "ocr_pending":
    case "statements_pending":
    case "indexing_pending":
    case "chunks_pending":
    case "ocr_ready":
    case "statements_ready":
    case "indexed":
    default:
      return {
        level: "success",
        title: "Upload complete",
        description: `${fileName} is now synced to the project.`,
      };
  }
}

export function showUploadFinishedToast(
  fileName: string,
  document: ProjectDocumentSummaryRead,
) {
  const uploadToast = uploadFinishedToastForDocument(fileName, document);
  if (uploadToast.level === "warning") {
    toast.warning(uploadToast.title, {
      description: uploadToast.description,
    });
    return;
  }

  toast.success(uploadToast.title, {
    description: uploadToast.description,
  });
}

export function uploadErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Upload failed.";
}
