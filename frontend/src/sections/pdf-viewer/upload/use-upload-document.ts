import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  uploadProjectDocument,
  type ProjectDocumentSummaryRead,
  type ExtractionPipelineSettings,
} from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import {
  showUploadFinishedToast,
  uploadErrorMessage,
} from "./upload-document-messages";
import type { UploadDocumentMutationVariables } from "./local-upload-types";

export const LOCAL_UPLOAD_MUTATION_GC_TIME_MS =
  typeof window === "undefined" ? 100 : 10 * 60 * 1000;

export function upsertDocumentInProjectDocuments(
  documents: ProjectDocumentSummaryRead[] | undefined,
  document: ProjectDocumentSummaryRead,
): ProjectDocumentSummaryRead[] {
  if (!documents) return [document];
  return [document, ...documents.filter((item) => item.id !== document.id)];
}

export function useUploadDocument(options: {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  onSuccess?: (
    document: ProjectDocumentSummaryRead,
    variables: UploadDocumentMutationVariables,
  ) => void;
  onError?: (error: Error, variables: UploadDocumentMutationVariables) => void;
  uploadFailureDescription?: (
    error: Error,
    variables: UploadDocumentMutationVariables,
  ) => string;
}) {
  const queryClient = useQueryClient();

  return useMutation<
    ProjectDocumentSummaryRead,
    Error,
    UploadDocumentMutationVariables
  >({
    gcTime: LOCAL_UPLOAD_MUTATION_GC_TIME_MS,
    mutationKey: mutationKeys.uploadDocument(options.apiUrl),
    mutationFn: ({ file, projectId }) =>
      uploadProjectDocument(
        options.apiUrl,
        projectId,
        file,
        file.name,
        options.extractionSettings,
      ),
    onSuccess: (document, variables) => {
      const projectDocumentsKey = queryKeys.projectDocuments(
        options.apiUrl,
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
      showUploadFinishedToast(variables.file.name, document);
      options.onSuccess?.(document, variables);
    },
    onError: (error, variables) => {
      const message = uploadErrorMessage(error);
      logApiError("Failed to upload document", error);
      toast.error("Upload failed", {
        description:
          options.uploadFailureDescription?.(error, variables) ?? message,
      });
      options.onError?.(error, variables);
    },
  });
}
