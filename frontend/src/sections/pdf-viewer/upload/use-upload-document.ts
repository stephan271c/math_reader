import { useCallback } from "react";
import {
  useMutation,
  useQueryClient,
  type QueryClient,
} from "@tanstack/react-query";
import { toast } from "sonner";

import {
  uploadProjectDocument,
  type DocumentRead,
  type ExtractionPipelineSettings,
} from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  showUploadFinishedToast,
  uploadErrorMessage,
} from "./upload-document-messages";
import {
  isUploadDocumentMutationVariables,
  type UploadDocumentMutationVariables,
} from "./local-upload-types";

export const LOCAL_UPLOAD_MUTATION_GC_TIME_MS =
  typeof window === "undefined" ? 100 : 10 * 60 * 1000;

export const uploadDocumentMutationKeys = {
  all: (apiUrl: string) =>
    ["backend", apiUrl, "projects", "documents", "upload"] as const,
};

export function hasPendingUploadDocumentMutation(
  queryClient: QueryClient,
  apiUrl: string,
  tempId: string,
): boolean {
  return queryClient
    .getMutationCache()
    .findAll({ mutationKey: uploadDocumentMutationKeys.all(apiUrl) })
    .some((mutation) => {
      return (
        mutation.state.status === "pending" &&
        isUploadDocumentMutationVariables(mutation.state.variables) &&
        mutation.state.variables.tempId === tempId
      );
    });
}

export function upsertDocumentInProjectDocuments(
  documents: DocumentRead[] | undefined,
  document: DocumentRead,
): DocumentRead[] {
  if (!documents) return [document];
  return [document, ...documents.filter((item) => item.id !== document.id)];
}

export function useUploadDocument(options: {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  onSuccess?: (
    document: DocumentRead,
    variables: UploadDocumentMutationVariables,
  ) => void;
  onError?: (error: Error, variables: UploadDocumentMutationVariables) => void;
  uploadFailureDescription?: (
    error: Error,
    variables: UploadDocumentMutationVariables,
  ) => string;
}) {
  const queryClient = useQueryClient();

  const mutation = useMutation<
    DocumentRead,
    Error,
    UploadDocumentMutationVariables
  >({
    gcTime: LOCAL_UPLOAD_MUTATION_GC_TIME_MS,
    mutationKey: uploadDocumentMutationKeys.all(options.apiUrl),
    mutationFn: ({ file, fileName, projectId }) =>
      uploadProjectDocument(
        options.apiUrl,
        projectId,
        file,
        fileName,
        options.extractionSettings,
      ),
    onSuccess: (document, variables) => {
      const projectDocumentsKey = queryKeys.projectDocuments(
        options.apiUrl,
        variables.projectId,
      );
      queryClient.setQueryData<DocumentRead[]>(projectDocumentsKey, (current) =>
        upsertDocumentInProjectDocuments(current, document),
      );
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: projectDocumentsKey,
      });
      showUploadFinishedToast(variables.fileName, document);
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

  const isPendingForTempId = useCallback(
    (tempId: string) =>
      hasPendingUploadDocumentMutation(queryClient, options.apiUrl, tempId),
    [options.apiUrl, queryClient],
  );

  return {
    ...mutation,
    isPendingForTempId,
  };
}
