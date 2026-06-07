"use client";

import { useCallback, useState } from "react";
import { toast } from "sonner";

import {
  resumeDocumentStatements,
  retryDocumentOcr,
  type DocumentRead,
  type ExtractionPipelineSettings,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

interface UseDocumentProcessingRetryOptions {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  projectId: string;
  refreshProjectDocuments: (projectIdOverride?: string) => void;
}

export function useDocumentProcessingRetry(
  options: UseDocumentProcessingRetryOptions,
) {
  const { apiUrl, extractionSettings, projectId, refreshProjectDocuments } =
    options;
  const [retryingDocumentIds, setRetryingDocumentIds] = useState<Set<string>>(
    () => new Set(),
  );

  const retryProcessing = useCallback(
    async (
      document: Pick<DocumentRead, "id" | "status">,
      retryOptions?: { forceRefresh?: boolean },
    ) => {
      const documentId = document.id;
      if (retryingDocumentIds.has(documentId)) return;
      const forceRefresh = retryOptions?.forceRefresh === true;

      setRetryingDocumentIds((current) => new Set(current).add(documentId));
      try {
        if (document.status === "statement_failed") {
          await resumeDocumentStatements(
            apiUrl,
            documentId,
            extractionSettings,
            { forceRefresh },
          );
        } else {
          await retryDocumentOcr(apiUrl, documentId, extractionSettings);
        }
        refreshProjectDocuments(projectId);
        toast.success(
          document.status === "statement_failed" && forceRefresh
            ? "Statement extraction restarted"
            : document.status === "statement_failed"
              ? "Statement extraction queued"
              : "OCR queued",
          {
            description:
              document.status === "statement_failed" && forceRefresh
                ? "Cached extraction parts were cleared and the document has been queued again."
                : document.status === "statement_failed"
                  ? "The document has been queued to resume statement extraction."
                  : "The document has been queued for OCR processing.",
          },
        );
      } catch (error) {
        logApiError("Failed to retry document processing", error);
        const message =
          error instanceof Error
            ? error.message
            : document.status === "statement_failed" && forceRefresh
              ? "Statement extraction restart failed."
              : document.status === "statement_failed"
                ? "Statement extraction resume failed."
                : "OCR retry failed.";
        toast.error(
          document.status === "statement_failed" && forceRefresh
            ? "Restart extraction failed"
            : document.status === "statement_failed"
              ? "Resume extraction failed"
              : "OCR retry failed",
          {
            description: message,
          },
        );
      } finally {
        setRetryingDocumentIds((current) => {
          const next = new Set(current);
          next.delete(documentId);
          return next;
        });
      }
    },
    [
      apiUrl,
      extractionSettings,
      projectId,
      refreshProjectDocuments,
      retryingDocumentIds,
    ],
  );

  return {
    retryingDocumentIds,
    retryProcessing,
  };
}
