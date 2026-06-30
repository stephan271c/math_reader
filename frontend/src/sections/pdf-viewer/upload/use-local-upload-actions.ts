import { useCallback, type RefObject } from "react";
import { toast } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import type { LocalUploadDraft } from "./local-upload-types";
import { localUploadBackendDocumentIdsByTempId } from "./use-local-upload-drafts";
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
  resolveSelectedDocumentIds: (input: {
    backendDocumentIdOverrides?: Record<string, string>;
    localUploadBackendDocumentIds: Record<string, string>;
  }) => string[];
}

interface UseLocalUploadActionsOptions {
  adapter: LocalUploadAdapterPort;
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  forgetLocalUploadDraft: (tempId: string) => void;
  getUploadProjectId: (file: File) => Promise<string | null>;
  localUploadDraftsRef: RefObject<Record<string, LocalUploadDraft>>;
  rememberLocalUploadDraft: (draft: LocalUploadDraft) => void;
  setSelectedDocumentIds: (documentIds: string[]) => void;
  updateLocalUploadDraft: (
    tempId: string,
    patch: Partial<
      Pick<LocalUploadDraft, "backendDocumentId" | "fileName" | "projectId">
    >,
  ) => void;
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

function isPreviewOpenAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export function useLocalUploadActions({
  adapter,
  apiUrl,
  extractionSettings,
  forgetLocalUploadDraft,
  getUploadProjectId,
  localUploadDraftsRef,
  rememberLocalUploadDraft,
  setSelectedDocumentIds,
  updateLocalUploadDraft,
}: UseLocalUploadActionsOptions) {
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
      const draft = localUploadDraftsRef.current[variables.tempId];
      if (!draft || !adapter.hasPreview(variables.tempId)) {
        return;
      }
      updateLocalUploadDraft(variables.tempId, {
        backendDocumentId: doc.id,
        fileName: variables.fileName,
        projectId: variables.projectId,
      });
      const localUploadBackendDocumentIds =
        localUploadBackendDocumentIdsByTempId({
          ...localUploadDraftsRef.current,
          [variables.tempId]: {
            ...draft,
            tempId: variables.tempId,
            projectId: variables.projectId,
            fileName: variables.fileName,
            file: variables.file,
            backendDocumentId: doc.id,
          },
        });
      const selectedDocumentIds = adapter.resolveSelectedDocumentIds({
        backendDocumentIdOverrides: { [variables.tempId]: doc.id },
        localUploadBackendDocumentIds,
      });
      setSelectedDocumentIds(selectedDocumentIds);
    },
  });

  const uploadLocalDocument = useCallback(
    (options: UploadLocalDocumentOptions) => {
      if (pendingUploadTempIds.has(options.viewerDocumentId)) {
        return;
      }
      uploadDocumentMutation.mutate({
        failureDescriptionPrefix: options.failureDescriptionPrefix,
        file: options.file,
        fileName: options.file.name,
        projectId: options.projectId,
        tempId: options.viewerDocumentId,
      });
    },
    [pendingUploadTempIds, uploadDocumentMutation],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      if (!isPdfFile(file)) {
        toast.error("Only PDF files are supported.");
        return;
      }

      const targetProjectId = await getUploadProjectId(file);
      if (!targetProjectId) {
        return;
      }

      const tempId = crypto.randomUUID();
      try {
        await adapter.openPreview({
          file,
          fileName: file.name,
          tempId,
        });

        rememberLocalUploadDraft({
          tempId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
        });
        const localUploadBackendDocumentIds =
          localUploadBackendDocumentIdsByTempId(localUploadDraftsRef.current);
        const selectedDocumentIds = adapter.resolveSelectedDocumentIds({
          localUploadBackendDocumentIds,
        });
        setSelectedDocumentIds(selectedDocumentIds);

        uploadLocalDocument({
          failureDescriptionPrefix:
            "The PDF is viewable locally, but backend upload failed.",
          file,
          projectId: targetProjectId,
          viewerDocumentId: tempId,
        });
      } catch (error) {
        if (isPreviewOpenAbort(error)) {
          return;
        }
        forgetLocalUploadDraft(tempId);
        const nextSelectedDocumentIds = adapter.resolveSelectedDocumentIds({
          localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
            localUploadDraftsRef.current,
          ),
        });
        setSelectedDocumentIds(nextSelectedDocumentIds);
        toast.error("Failed to open PDF", {
          description:
            error instanceof Error ? error.message : "Unable to open the PDF.",
        });
      }
    },
    [
      adapter,
      forgetLocalUploadDraft,
      getUploadProjectId,
      localUploadDraftsRef,
      rememberLocalUploadDraft,
      setSelectedDocumentIds,
      uploadLocalDocument,
    ],
  );

  const retryUpload = useCallback(
    (viewerDocumentId: string) => {
      const draft = localUploadDraftsRef.current[viewerDocumentId];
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
    [localUploadDraftsRef, pendingUploadTempIds, uploadLocalDocument],
  );

  return { openLocalDocument, retryUpload };
}
