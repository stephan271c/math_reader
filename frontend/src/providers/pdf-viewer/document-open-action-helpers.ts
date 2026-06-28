import { toast } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import {
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export const LOCAL_UPLOAD_RETRY_MISSING_FILE_MESSAGE =
  "The original file is no longer available. Re-upload the PDF.";
export const LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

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
        description: `${fileName} is synced to the project. Resume or restart extraction from the document list.`,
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
  document: DocumentRead,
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

export function pdfOpenErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Unable to open the PDF.";
}

export function uploadErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Upload failed.";
}

export function syncFromManagerSafely(syncFromManager: () => void): void {
  try {
    syncFromManager();
  } catch (error) {
    logApiError("Failed to sync PDF viewer state", error);
  }
}

export function resolvedDocumentOrder(
  documentOrder: string[],
  viewerDocuments: ViewerState["documents"],
  overrides: Record<string, string> = {},
): string[] {
  return documentOrder.map(
    (viewerId) =>
      overrides[viewerId] ??
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
        { documents: viewerDocuments },
        viewerId,
      ),
  );
}

export function isPdfFile(file: File): boolean {
  return (
    file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")
  );
}

export function isCurrentUploadAttempt(
  document: ViewerState["documents"][string],
  attemptId: string,
): boolean {
  return (
    document?.source === "local-upload" &&
    document.upload.status === "uploading" &&
    document.upload.attemptId === attemptId
  );
}
