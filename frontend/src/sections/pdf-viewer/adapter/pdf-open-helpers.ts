import { logApiError } from "@/lib/frontend-logger";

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
