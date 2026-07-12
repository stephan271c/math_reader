import { useCallback } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import { mutationKeys } from "@/lib/query-keys";
import type { LocalUploadDraftStore } from "./local-upload-draft-store";
import { isUploadDocumentMutationVariables } from "./local-upload-types";
import { usePendingLocalUploadTempIds } from "./use-local-upload-list-state";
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
  getUploadProjectId: (file: File) => Promise<string | null>;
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

export function useLocalUploadActions({
  adapter,
  apiUrl,
  extractionSettings,
  getUploadProjectId,
  localUploadDraftStore,
}: UseLocalUploadActionsOptions) {
  const queryClient = useQueryClient();
  const pendingUploadTempIds = usePendingLocalUploadTempIds(apiUrl);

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
        !localUploadDraftStore.isActiveGeneration(variables.storeGeneration) ||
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
      const hasCanonicalPendingUpload = queryClient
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
            variables.tempId === options.viewerDocumentId
          );
        });
      if (
        pendingUploadTempIds.has(options.viewerDocumentId) ||
        hasCanonicalPendingUpload
      ) {
        return;
      }

      const draft = localUploadDraftStore.getDraft(options.viewerDocumentId);
      const storeGeneration = localUploadDraftStore.getGeneration();
      if (
        !draft ||
        draft.file !== options.file ||
        draft.projectId !== options.projectId ||
        !localUploadDraftStore.isActiveGeneration(storeGeneration)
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
        storeGeneration,
        tempId: options.viewerDocumentId,
      });
    },
    [
      apiUrl,
      localUploadDraftStore,
      pendingUploadTempIds,
      queryClient,
      uploadDocumentMutation,
    ],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      if (!isPdfFile(file)) {
        toast.error("Only PDF files are supported.");
        return;
      }

      const scopeToken = localUploadDraftStore.createOpenScopeToken(apiUrl);
      if (!scopeToken) return;
      const targetProjectId = await getUploadProjectId(file);
      if (!targetProjectId) return;
      const storeGeneration = localUploadDraftStore.claimOpenScope(
        scopeToken,
        targetProjectId,
      );
      if (storeGeneration === null) return;

      const tempId = crypto.randomUUID();
      try {
        await adapter.openPreview({
          file,
          fileName: file.name,
          tempId,
        });
        if (
          !localUploadDraftStore.isActiveGeneration(storeGeneration) ||
          !adapter.hasPreview(tempId)
        ) {
          return;
        }

        localUploadDraftStore.remember({
          tempId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
        });

        uploadLocalDocument({
          failureDescriptionPrefix:
            "The PDF is viewable locally, but backend upload failed.",
          file,
          projectId: targetProjectId,
          viewerDocumentId: tempId,
        });
      } catch (error) {
        if (!localUploadDraftStore.isActiveGeneration(storeGeneration)) {
          return;
        }
        localUploadDraftStore.forget(tempId);
        toast.error("Failed to open PDF", {
          description:
            error instanceof Error ? error.message : "Unable to open the PDF.",
        });
      }
    },
    [
      adapter,
      apiUrl,
      getUploadProjectId,
      localUploadDraftStore,
      uploadLocalDocument,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const draft = localUploadDraftStore.getDraft(viewerDocumentId);
      if (!draft) {
        return;
      }
      if (pendingUploadTempIds.has(viewerDocumentId)) {
        return;
      }
      uploadLocalDocument({
        file: draft.file,
        projectId: draft.projectId,
        viewerDocumentId,
      });
    },
    [localUploadDraftStore, pendingUploadTempIds, uploadLocalDocument],
  );

  return { openLocalDocument, retryUpload };
}
