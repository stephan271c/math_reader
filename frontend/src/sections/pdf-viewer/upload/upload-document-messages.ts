import { toast } from "sonner";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";

export function uploadFinishedToastForDocument(
  fileName: string,
  document: Pick<ProjectDocumentSummaryRead, "processing_status">,
): { description: string; level: "success" | "warning"; title: string } {
  const status = document.processing_status;
  if (status.failure === "failed") {
    switch (status.phase) {
      case "ocr":
        return {
          level: "warning",
          title: "PDF saved, OCR could not be queued",
          description: `${fileName} is synced to the project. Retry OCR from the document list.`,
        };
      case "statement_extraction":
        return {
          level: "warning",
          title: "PDF saved, statement extraction failed",
          description: `${fileName} is synced to the project. Resume extraction from the document list.`,
        };
      case "embedding":
        return {
          level: "warning",
          title: "PDF saved, indexing failed",
          description: `${fileName} is synced to the project, but indexing did not finish.`,
        };
    }
  }
  return {
    level: "success",
    title: "Upload complete",
    description: `${fileName} is now synced to the project.`,
  };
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
