import { useMutation, useQueryClient } from "@tanstack/react-query";

import {
  uploadProjectDocument,
  type DocumentRead,
  type ExtractionPipelineSettings,
} from "@/lib/backend-api";
import { queryKeys } from "@/lib/query-keys";

export interface UploadDocumentMutationVariables {
  file: File;
  projectId: string;
}

export function useUploadDocumentMutation(options: {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
}) {
  const queryClient = useQueryClient();

  return useMutation<DocumentRead, Error, UploadDocumentMutationVariables>({
    mutationFn: ({ file, projectId }) =>
      uploadProjectDocument(
        options.apiUrl,
        projectId,
        file,
        file.name,
        options.extractionSettings,
      ),
    onSuccess: (_document, variables) => {
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectDocuments(
          options.apiUrl,
          variables.projectId,
        ),
      });
    },
  });
}
