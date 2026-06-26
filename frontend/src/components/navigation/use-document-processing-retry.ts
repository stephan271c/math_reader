"use client";

import { useCallback, useRef, useState } from "react";
import { toast } from "sonner";

import {
  resumeDocumentStatements,
  retryDocumentOcr,
  type ExtractionPipelineSettings,
} from "@/lib/backend-api";
import type { DocumentProcessingRetryIntent } from "@/lib/document-processing-retry-intents";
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
  const retryingDocumentIdsRef = useRef<Set<string>>(new Set());

  const retryProcessing = useCallback(
    async (intent: DocumentProcessingRetryIntent) => {
      const documentId = intent.documentId;
      if (retryingDocumentIdsRef.current.has(documentId)) return;

      retryingDocumentIdsRef.current.add(documentId);
      setRetryingDocumentIds((current) => new Set(current).add(documentId));
      try {
        await dispatchRetryIntent(apiUrl, extractionSettings, intent);
        refreshProjectDocuments(projectId);
        const successToast = retrySuccessToast(intent);
        toast.success(successToast.title, {
          description: successToast.description,
        });
      } catch (error) {
        logApiError("Failed to retry document processing", error);
        const message =
          error instanceof Error ? error.message : retryFallbackError(intent);
        toast.error(retryErrorTitle(intent), {
          description: message,
        });
      } finally {
        retryingDocumentIdsRef.current.delete(documentId);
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
    ],
  );

  return {
    retryingDocumentIds,
    retryProcessing,
  };
}

async function dispatchRetryIntent(
  apiUrl: string,
  extractionSettings: ExtractionPipelineSettings,
  intent: DocumentProcessingRetryIntent,
) {
  switch (intent.type) {
    case "resume-statements":
      await resumeDocumentStatements(
        apiUrl,
        intent.documentId,
        extractionSettings,
      );
      return;
    case "restart-statements":
      await resumeDocumentStatements(
        apiUrl,
        intent.documentId,
        extractionSettings,
        { forceRefresh: true },
      );
      return;
    case "retry-ocr":
      await retryDocumentOcr(apiUrl, intent.documentId, extractionSettings);
      return;
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}

function retrySuccessToast(intent: DocumentProcessingRetryIntent): {
  description: string;
  title: string;
} {
  switch (intent.type) {
    case "resume-statements":
      return {
        title: "Statement extraction queued",
        description: "The document has been queued to resume statement extraction.",
      };
    case "restart-statements":
      return {
        title: "Statement extraction restarted",
        description:
          "Cached extraction parts were cleared and the document has been queued again.",
      };
    case "retry-ocr":
      return {
        title: "OCR queued",
        description: "The document has been queued for OCR processing.",
      };
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}

function retryFallbackError(intent: DocumentProcessingRetryIntent): string {
  switch (intent.type) {
    case "resume-statements":
      return "Statement extraction resume failed.";
    case "restart-statements":
      return "Statement extraction restart failed.";
    case "retry-ocr":
      return "OCR retry failed.";
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}

function retryErrorTitle(intent: DocumentProcessingRetryIntent): string {
  switch (intent.type) {
    case "resume-statements":
      return "Resume extraction failed";
    case "restart-statements":
      return "Restart extraction failed";
    case "retry-ocr":
      return "OCR retry failed";
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}
