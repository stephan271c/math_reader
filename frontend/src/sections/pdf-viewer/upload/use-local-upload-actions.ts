import { useCallback } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys } from "@/lib/query-keys";
import { useLatestRef } from "@/hooks/use-latest-ref";
import type { LocalUploadDraftStore } from "./local-upload-draft-store";
import type { LocalUploadOpenOperationOwner } from "./local-upload-open-operation-owner";
import { isUploadDocumentMutationVariables } from "./local-upload-types";
import { useUploadDocument } from "./use-upload-document";
import { uploadErrorMessage } from "./upload-document-messages";

export interface LocalUploadAdapterPort {
  hasPreview: (viewerDocumentId: string) => boolean;
  openPreview: (input: {
    file: File;
    fileName: string;
    tempId: string;
  }) => Promise<void>;
}

interface UseLocalUploadActionsOptions {
  adapter: LocalUploadAdapterPort;
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  localUploadDraftStore: LocalUploadDraftStore;
  localUploadOpenOperationOwner: LocalUploadOpenOperationOwner;
  getUploadProjectId: (file: File) => Promise<string | null>;
  projectId: string;
  selectProject: (projectId: string) => Promise<void>;
}

interface UploadLocalDocumentOptions {
  failureDescriptionPrefix?: string;
  file: File;
  projectId: string;
  viewerDocumentId: string;
}

function isPdfFile(file: File): boolean {
  return (
    file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")
  );
}

export function hasPendingLocalUploadMutation(
  queryClient: QueryClient,
  apiUrl: string,
  tempId: string,
): boolean {
  return queryClient
    .getMutationCache()
    .findAll({
      exact: true,
      mutationKey: mutationKeys.uploadDocument(apiUrl),
      status: "pending",
    })
    .some((mutation) => {
      const variables = mutation.state.variables;
      return (
        isUploadDocumentMutationVariables(variables) &&
        variables.tempId === tempId
      );
    });
}

export function useLocalUploadActions({
  adapter,
  apiUrl,
  extractionSettings,
  getUploadProjectId,
  localUploadDraftStore,
  localUploadOpenOperationOwner,
  projectId,
  selectProject,
}: UseLocalUploadActionsOptions) {
  const queryClient = useQueryClient();
  const currentScopeRef = useLatestRef({ apiUrl, projectId });

  const uploadDocumentMutation = useUploadDocument({
    apiUrl,
    extractionSettings,
    uploadFailureDescription: (error, variables) => {
      const message = uploadErrorMessage(error);
      const prefix = variables.failureDescriptionPrefix;
      return prefix ? `${prefix} ${message}` : message;
    },
    onSuccess: (doc, variables) => {
      const draft = localUploadDraftStore.getDraft(variables.tempId);
      if (
        !draft ||
        draft.uploadRequestId !== variables.requestId ||
        draft.file !== variables.file ||
        draft.projectId !== variables.projectId ||
        !adapter.hasPreview(variables.tempId)
      ) {
        return;
      }
      localUploadDraftStore.update(variables.tempId, {
        backendDocumentId: doc.id,
        fileName: variables.fileName,
        projectId: variables.projectId,
      });
    },
  });

  const uploadLocalDocument = useCallback(
    (options: UploadLocalDocumentOptions) => {
      // React publication can lag a same-turn second command. TanStack has
      // already installed the authoritative pending mutation synchronously.
      if (
        hasPendingLocalUploadMutation(
          queryClient,
          apiUrl,
          options.viewerDocumentId,
        )
      ) {
        return;
      }

      const draft = localUploadDraftStore.getDraft(options.viewerDocumentId);
      if (
        !draft ||
        draft.file !== options.file ||
        draft.projectId !== options.projectId
      ) {
        return;
      }
      const requestId = crypto.randomUUID();
      localUploadDraftStore.update(options.viewerDocumentId, {
        uploadRequestId: requestId,
      });
      uploadDocumentMutation.mutate({
        failureDescriptionPrefix: options.failureDescriptionPrefix,
        file: options.file,
        fileName: options.file.name,
        projectId: options.projectId,
        requestId,
        tempId: options.viewerDocumentId,
      });
    },
    [apiUrl, localUploadDraftStore, queryClient, uploadDocumentMutation],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      if (!isPdfFile(file)) {
        toast.error("Only PDF files are supported.");
        return;
      }

      await localUploadOpenOperationOwner.open(
        { apiUrl, file, projectId },
        {
          createTempId: () => crypto.randomUUID(),
          getUploadProjectId,
          hasPreview: adapter.hasPreview,
          openPreview: adapter.openPreview,
          readCurrentScope: () => currentScopeRef.current,
          remember: (draft) => localUploadDraftStore.remember(draft),
          reportPreviewError: (error) => {
            toast.error("Failed to open PDF", {
              description:
                error instanceof Error
                  ? error.message
                  : "Unable to open the PDF.",
            });
          },
          reportProjectResolutionError: (error) => {
            logApiError("Failed to upload document", error);
            toast.error("Upload failed", {
              description: uploadErrorMessage(error),
            });
          },
          selectProject,
          startUpload: ({
            file: uploadFile,
            projectId: targetProjectId,
            tempId,
          }) =>
            uploadLocalDocument({
              failureDescriptionPrefix:
                "The PDF is viewable locally, but backend upload failed.",
              file: uploadFile,
              projectId: targetProjectId,
              viewerDocumentId: tempId,
            }),
        },
      );
    },
    [
      adapter,
      apiUrl,
      currentScopeRef,
      getUploadProjectId,
      localUploadDraftStore,
      localUploadOpenOperationOwner,
      projectId,
      selectProject,
      uploadLocalDocument,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const draft = localUploadDraftStore.getDraft(viewerDocumentId);
      if (!draft) {
        return;
      }
      uploadLocalDocument({
        file: draft.file,
        projectId: draft.projectId,
        viewerDocumentId,
      });
    },
    [localUploadDraftStore, uploadLocalDocument],
  );

  return { openLocalDocument, retryUpload };
}
