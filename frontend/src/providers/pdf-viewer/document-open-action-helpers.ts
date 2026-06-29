import { logApiError } from "@/lib/frontend-logger";
import {
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  type ViewerDocumentBackendLookup,
  type ViewerState,
} from "@/lib/pdf-viewer-state";

export const LOCAL_UPLOAD_RETRY_MISSING_PROJECT_MESSAGE =
  "No active project is available. Select a project, then retry upload.";

export function pdfOpenErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Unable to open the PDF.";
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
  lookup: ViewerDocumentBackendLookup = {},
): string[] {
  return documentOrder.map(
    (viewerId) =>
      overrides[viewerId] ??
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
        { documents: viewerDocuments },
        viewerId,
        lookup,
      ),
  );
}

export function isPdfFile(file: File): boolean {
  return (
    file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")
  );
}
