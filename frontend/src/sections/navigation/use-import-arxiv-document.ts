"use client";

import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";
import { toast } from "sonner";

import {
  importArxivProjectDocument,
  type ProjectDocumentSummaryRead,
  type ExtractionPipelineSettings,
} from "@/lib/api/backend";
import { isApiErrorCode } from "@/lib/api/errors";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import { upsertDocumentInProjectDocuments } from "@/sections/pdf-viewer/upload/use-upload-document";

export interface ImportArxivDocumentMutationVariables {
  apiUrl: string;
  arxivIdentifier: string;
  extractionSettings: ExtractionPipelineSettings;
  projectId: string;
}

export interface PendingArxivImport {
  arxivIdentifier: string;
  submittedAt: number;
}

export function arxivImportErrorMessage(error: unknown): string {
  if (
    isApiErrorCode(error, "invalid_arxiv_identifier") ||
    isApiErrorCode(error, "request_validation_failed")
  ) {
    return "Enter a supported arXiv ID or URL, such as /abs/2012.40013 or /pdf/2012.40013.";
  }
  if (isApiErrorCode(error, "arxiv_document_not_found")) {
    return "No PDF was found for that exact arXiv document version.";
  }
  if (
    isApiErrorCode(error, "arxiv_pdf_unavailable") ||
    isApiErrorCode(error, "arxiv_download_too_large")
  ) {
    return "The arXiv PDF could not be downloaded. Check the identifier or try again later.";
  }
  if (isApiErrorCode(error, "arxiv_metadata_unavailable")) {
    return "arXiv metadata is temporarily unavailable. Try again in a moment.";
  }
  if (error instanceof TypeError) {
    return "Could not reach the server. Check your connection and try again.";
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "The arXiv import could not be completed. Try again.";
}

export function useImportArxivDocument(
  apiUrl: string,
  options: {
    onSuccess?: (document: ProjectDocumentSummaryRead) => void;
  } = {},
) {
  const queryClient = useQueryClient();

  return useMutation<
    ProjectDocumentSummaryRead,
    Error,
    ImportArxivDocumentMutationVariables
  >({
    mutationKey: mutationKeys.importArxivDocument(apiUrl),
    mutationFn: (variables) =>
      importArxivProjectDocument(
        variables.apiUrl,
        variables.projectId,
        variables.arxivIdentifier,
        variables.extractionSettings,
      ),
    onError: (error) => {
      logApiError("Failed to import arXiv document", error);
      toast.error("arXiv import failed", {
        description: arxivImportErrorMessage(error),
      });
    },
    onSuccess: (document, variables) => {
      const projectDocumentsKey = queryKeys.projectDocuments(
        variables.apiUrl,
        variables.projectId,
      );
      queryClient.setQueryData<ProjectDocumentSummaryRead[]>(
        projectDocumentsKey,
        (current) => upsertDocumentInProjectDocuments(current, document),
      );
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: projectDocumentsKey,
      });
      options.onSuccess?.(document);
    },
  });
}

export function usePendingArxivImports(
  apiUrl: string,
  projectId: string,
): PendingArxivImport[] {
  const pendingImports = useMutationState<
    PendingArxivImport & { projectId: string }
  >({
    filters: {
      mutationKey: mutationKeys.importArxivDocument(apiUrl),
      status: "pending",
    },
    select: (mutation) => {
      const variables = mutation.state
        .variables as ImportArxivDocumentMutationVariables;
      return {
        arxivIdentifier: variables.arxivIdentifier,
        projectId: variables.projectId,
        submittedAt: mutation.state.submittedAt,
      };
    },
  });

  return pendingImports
    .filter((pendingImport) => pendingImport.projectId === projectId)
    .map(({ arxivIdentifier, submittedAt }) => ({
      arxivIdentifier,
      submittedAt,
    }));
}
