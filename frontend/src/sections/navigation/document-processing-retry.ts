"use client";

import { useMemo, useRef } from "react";
import {
  useMutation,
  useMutationState,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import { toast } from "sonner";

import {
  resumeDocumentStatements,
  retryDocumentOcr,
  type ProjectDocumentSummaryRead,
  type ExtractionPipelineSettings,
} from "@/lib/api/backend";
import {
  getProjectDocumentStatuses,
  retryDocumentRag,
  retryDocumentMetadataExtraction,
} from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { documentStatusRetryCategory } from "@/lib/document-status";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import { patchProjectDocumentStatuses } from "@/lib/workspace/project-document-cache";

export type DocumentProcessingRetryIntent =
  | { type: "resume-statements"; documentId: string }
  | { type: "retry-ocr"; documentId: string }
  | { type: "resume-indexing"; documentId: string }
  | { type: "retry-metadata"; documentId: string };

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
  document: Pick<
    ProjectDocumentSummaryRead,
    "id" | "processing_status" | "metadata_status"
  >,
): DocumentProcessingRetryIntent[] {
  const processing = pipelineRetryIntentsForDocument(document);
  return document.metadata_status === "failed"
    ? [...processing, { type: "retry-metadata", documentId: document.id }]
    : processing;
}

function pipelineRetryIntentsForDocument(
  document: Pick<ProjectDocumentSummaryRead, "id" | "processing_status">,
): DocumentProcessingRetryIntent[] {
  const status = document.processing_status;
  if (status.phase === "embedding" && status.failure === "interrupted") {
    return [{ type: "resume-indexing", documentId: document.id }];
  }
  if (
    status.phase === "statement_extraction" &&
    status.failure === "interrupted"
  ) {
    return [{ type: "resume-statements", documentId: document.id }];
  }
  if (
    status.phase === "ocr" &&
    status.failure === null &&
    status.total !== null &&
    status.completed >= status.total
  ) {
    return [{ type: "resume-statements", documentId: document.id }];
  }

  switch (documentStatusRetryCategory(document)) {
    case "statements":
      return [{ type: "resume-statements", documentId: document.id }];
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
      mutationKey: mutationKeys.documentProcessingRetry(),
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
    mutationKey: mutationKeys.documentProcessingRetry(),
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
    onSuccess: async (_data, variables) => {
      if (variables.intent.type === "retry-metadata") {
        queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
          queryKeys.projectDocuments(variables.projectId),
          (current) =>
            current?.map((document) =>
              document.id === variables.intent.documentId
                ? { ...document, metadata_status: "pending" }
                : document,
            ),
        );
      }
      try {
        await refreshRetriedProjectDocumentStatus(queryClient, variables);
      } catch (error) {
        logApiError("Failed to observe retried document processing", error);
      }
      if (variables.intent.type !== "retry-metadata") {
        await queryClient.invalidateQueries({
          exact: true,
          queryKey: queryKeys.projectDocuments(variables.projectId),
        });
      }
      const successToast = retrySuccessToast(variables.intent);
      toast.success(successToast.title, {
        description: successToast.description,
      });
    },
  });

  const retryProcessing = async (intent: DocumentProcessingRetryIntent) => {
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
  };

  return {
    retryingDocumentIds,
    retryProcessing,
  };
}

export async function refreshRetriedProjectDocumentStatus(
  queryClient: QueryClient,
  variables: Pick<
    DocumentProcessingRetryMutationVariables,
    "apiUrl" | "intent" | "projectId"
  >,
): Promise<void> {
  const statuses = await getProjectDocumentStatuses({
    client: backendClient(variables.apiUrl),
    body: { document_ids: [variables.intent.documentId] },
    path: { project_id: variables.projectId },
  });
  queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
    queryKeys.projectDocuments(variables.projectId),
    (current) => patchProjectDocumentStatuses(current, statuses),
  );
}

async function dispatchRetryIntent(
  apiUrl: string,
  extractionSettings: ExtractionPipelineSettings,
  intent: DocumentProcessingRetryIntent,
) {
  switch (intent.type) {
    case "retry-metadata":
      await retryDocumentMetadataExtraction({
        client: backendClient(apiUrl),
        path: { document_id: intent.documentId },
      });
      return;
    case "resume-statements":
      await resumeDocumentStatements(
        apiUrl,
        intent.documentId,
        extractionSettings,
      );
      return;
    case "retry-ocr":
      await retryDocumentOcr(apiUrl, intent.documentId, extractionSettings);
      return;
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
    case "retry-metadata":
      return {
        title: "Document metadata queued",
        description: "Title and concept extraction has been queued.",
      };
    case "resume-statements":
      return {
        title: "Statement extraction queued",
        description:
          "The document has been queued to resume statement extraction.",
      };
    case "retry-ocr":
      return {
        title: "OCR queued",
        description: "The document has been queued for OCR processing.",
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
    case "retry-metadata":
      return "Document metadata retry failed.";
    case "resume-statements":
      return "Statement extraction resume failed.";
    case "retry-ocr":
      return "OCR retry failed.";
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
    case "retry-metadata":
      return "Metadata retry failed";
    case "resume-statements":
      return "Resume extraction failed";
    case "retry-ocr":
      return "OCR retry failed";
    case "resume-indexing":
      return "Indexing resume failed";
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}
