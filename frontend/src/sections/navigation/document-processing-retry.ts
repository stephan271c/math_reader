"use client";

import { useCallback, useMemo, useRef } from "react";
import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";
import { toast } from "sonner";

import {
  resumeDocumentStatements,
  retryDocumentOcr,
  type DocumentRead,
  type ExtractionPipelineSettings,
} from "@/lib/api/backend";
import { retryDocumentRag } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { documentStatusRetryCategory } from "@/lib/document-status";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys, queryKeys } from "@/lib/query-keys";

export type DocumentProcessingRetryIntent =
  | { type: "resume-statements"; documentId: string }
  | { type: "restart-statements"; documentId: string }
  | { type: "retry-ocr"; documentId: string }
  | { type: "start-indexing"; documentId: string }
  | { type: "resume-indexing"; documentId: string };

interface UseDocumentProcessingRetryOptions {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  projectId: string;
}

interface DocumentProcessingRetryMutationVariables {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  intent: DocumentProcessingRetryIntent;
  projectId: string;
}

export function documentProcessingRetryIntentsForDocument(
  document: Pick<DocumentRead, "id" | "status" | "processing_progress"> &
    Pick<DocumentRead, "rag_indexing_state">,
): DocumentProcessingRetryIntent[] {
  if (document.rag_indexing_state === "interrupted") {
    return [{ type: "resume-indexing", documentId: document.id }];
  }
  if (
    document.status === "ocr_ready" &&
    document.processing_progress?.phase === "embedding"
  ) {
    return [{ type: "start-indexing", documentId: document.id }];
  }
  if (
    document.status === "indexing_pending" &&
    document.processing_progress?.phase === "embedding"
  ) {
    return [];
  }
  if (document.status === "statements_pending") {
    return [{ type: "resume-statements", documentId: document.id }];
  }
  if (document.status === "ocr_ready") {
    return [
      { type: "resume-statements", documentId: document.id },
      { type: "restart-statements", documentId: document.id },
    ];
  }

  switch (documentStatusRetryCategory(document.status)) {
    case "statements":
      return [
        { type: "resume-statements", documentId: document.id },
        { type: "restart-statements", documentId: document.id },
      ];
    case "ocr":
      return [{ type: "retry-ocr", documentId: document.id }];
    case "indexing":
      return [];
    case null:
      return [];
  }
}

function isRetryMutationVariables(
  value: unknown,
): value is DocumentProcessingRetryMutationVariables {
  return (
    typeof value === "object" &&
    value !== null &&
    "intent" in value &&
    typeof value.intent === "object" &&
    value.intent !== null &&
    "documentId" in value.intent &&
    typeof value.intent.documentId === "string"
  );
}

export function useDocumentProcessingRetry(
  options: UseDocumentProcessingRetryOptions,
) {
  const { apiUrl, extractionSettings, projectId } = options;
  const queryClient = useQueryClient();
  const pendingDocumentIds = useMutationState<string | null>({
    filters: {
      mutationKey: mutationKeys.documentProcessingRetry(apiUrl),
      status: "pending",
    },
    select: (mutation) => {
      const variables = isRetryMutationVariables(mutation.state.variables)
        ? mutation.state.variables
        : undefined;
      return variables?.intent.documentId ?? null;
    },
  });
  const retryingDocumentIds = useMemo(
    () =>
      new Set(
        pendingDocumentIds.filter(
          (documentId): documentId is string => documentId !== null,
        ),
      ),
    [pendingDocumentIds],
  );

  // Query mutation state drives the UI. This ref only closes the tiny gap before
  // React publishes mutation state, so duplicate same-document clicks stay no-op.
  const inFlightDocumentIdsRef = useRef<Set<string>>(new Set());

  const { mutateAsync } = useMutation<
    void,
    Error,
    DocumentProcessingRetryMutationVariables
  >({
    mutationKey: mutationKeys.documentProcessingRetry(apiUrl),
    mutationFn: ({ apiUrl, extractionSettings, intent }) =>
      dispatchRetryIntent(apiUrl, extractionSettings, intent),
    onError: (error, variables) => {
      logApiError("Failed to retry document processing", error);
      const message =
        error instanceof Error
          ? error.message
          : retryFallbackError(variables.intent);
      toast.error(retryErrorTitle(variables.intent), {
        description: message,
      });
    },
    onSuccess: (_data, variables) => {
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(
          variables.apiUrl,
          variables.projectId,
        ),
      });
      const successToast = retrySuccessToast(variables.intent);
      toast.success(successToast.title, {
        description: successToast.description,
      });
    },
  });

  const retryProcessing = useCallback(
    async (intent: DocumentProcessingRetryIntent) => {
      const documentId = intent.documentId;
      if (
        inFlightDocumentIdsRef.current.has(documentId) ||
        retryingDocumentIds.has(documentId)
      ) {
        return;
      }

      inFlightDocumentIdsRef.current.add(documentId);
      try {
        await mutateAsync({
          apiUrl,
          extractionSettings,
          intent,
          projectId,
        });
      } catch {
        // onError owns user-visible failure handling.
      } finally {
        inFlightDocumentIdsRef.current.delete(documentId);
      }
    },
    [apiUrl, extractionSettings, mutateAsync, projectId, retryingDocumentIds],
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
    case "start-indexing":
    case "resume-indexing":
      await retryDocumentRag({
        client: backendClient(apiUrl),
        path: { document_id: intent.documentId },
      });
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
        description:
          "The document has been queued to resume statement extraction.",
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
    case "start-indexing":
      return {
        title: "Indexing started",
        description: "The document has been queued for indexing.",
      };
    case "resume-indexing":
      return {
        title: "Indexing resumed",
        description: "The document has been queued to resume indexing.",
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
    case "start-indexing":
      return "Indexing start failed.";
    case "resume-indexing":
      return "Indexing resume failed.";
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
    case "start-indexing":
      return "Indexing start failed";
    case "resume-indexing":
      return "Indexing resume failed";
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}
