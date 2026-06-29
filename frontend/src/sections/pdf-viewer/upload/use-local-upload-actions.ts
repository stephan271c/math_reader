import { useCallback, useRef, type RefObject } from "react";
import { toast } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import type { LocalUploadDraft } from "./local-upload-types";
import { localUploadBackendDocumentIdsByTempId } from "./use-local-upload-drafts";
import { useUploadDocument } from "./use-upload-document";
import { uploadErrorMessage } from "./upload-document-messages";

export interface LocalUploadAdapterPort {
  currentDocumentOrder: () => string[] | null;
  hasPreview: (viewerDocumentId: string) => boolean;
  openPreview: (input: {
    fileName: string;
    openDocumentIds: string[];
    viewerDocumentId: string;
  }) => void;
  openPreviewBuffer: (input: {
    file: File;
    fileName: string;
    viewerDocumentId: string;
  }) => Promise<boolean>;
  removePreview: (viewerDocumentId: string) => void;
  resolveSelection: (input: {
    backendDocumentIdOverrides?: Record<string, string>;
    documentOrder?: string[];
    localUploadBackendDocumentIds: Record<string, string>;
  }) => string[] | null;
}

interface UseLocalUploadActionsOptions {
  adapter: LocalUploadAdapterPort;
  apiUrl: string;
  ensureUploadProject: (file: File) => Promise<string | null>;
  extractionSettings: ExtractionPipelineSettings;
  forgetLocalUploadDraft: (tempId: string) => void;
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

export function useLocalUploadActions({
  adapter,
  apiUrl,
  ensureUploadProject,
  extractionSettings,
  forgetLocalUploadDraft,
  localUploadDraftsRef,
  rememberLocalUploadDraft,
  setSelectedDocumentIds,
  updateLocalUploadDraft,
}: UseLocalUploadActionsOptions) {
  const uploadFailureDescriptionPrefixesRef = useRef<Record<string, string>>(
    {},
  );

  const uploadDocumentMutation = useUploadDocument({
    apiUrl,
    extractionSettings,
    uploadFailureDescription: (error, variables) => {
      const message = uploadErrorMessage(error);
      const prefix =
        uploadFailureDescriptionPrefixesRef.current[variables.tempId];
      return prefix ? `${prefix} ${message}` : message;
    },
    onSuccess: (doc, variables) => {
      delete uploadFailureDescriptionPrefixesRef.current[variables.tempId];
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
      const selectedDocumentIds = adapter.resolveSelection({
        backendDocumentIdOverrides: { [variables.tempId]: doc.id },
        localUploadBackendDocumentIds,
      });
      if (selectedDocumentIds) {
        setSelectedDocumentIds(selectedDocumentIds);
      }
    },
    onError: (_error, variables) => {
      delete uploadFailureDescriptionPrefixesRef.current[variables.tempId];
    },
  });

  const uploadLocalDocument = useCallback(
    (options: UploadLocalDocumentOptions) => {
      if (uploadDocumentMutation.isPendingForTempId(options.viewerDocumentId)) {
        return;
      }
      if (options.failureDescriptionPrefix) {
        uploadFailureDescriptionPrefixesRef.current[options.viewerDocumentId] =
          options.failureDescriptionPrefix;
      } else {
        delete uploadFailureDescriptionPrefixesRef.current[
          options.viewerDocumentId
        ];
      }
      void uploadDocumentMutation
        .mutateAsync({
          file: options.file,
          fileName: options.file.name,
          projectId: options.projectId,
          tempId: options.viewerDocumentId,
        })
        .catch(() => undefined);
    },
    [uploadDocumentMutation],
  );

  const openLocalDocument = useCallback(
    async (file: File): Promise<void> => {
      if (!isPdfFile(file)) {
        toast.error("Only PDF files are supported.");
        return;
      }

      if (!adapter.currentDocumentOrder()) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const targetProjectId = await ensureUploadProject(file);
      if (!targetProjectId) {
        return;
      }

      const documentOrder = adapter.currentDocumentOrder();
      if (!documentOrder) {
        toast.error("PDF viewer is still initializing.");
        return;
      }

      const tempId = crypto.randomUUID();
      try {
        const nextOrder = [...documentOrder, tempId];
        adapter.openPreview({
          viewerDocumentId: tempId,
          fileName: file.name,
          openDocumentIds: nextOrder,
        });
        rememberLocalUploadDraft({
          tempId,
          projectId: targetProjectId,
          fileName: file.name,
          file,
        });
        const localUploadBackendDocumentIds =
          localUploadBackendDocumentIdsByTempId(localUploadDraftsRef.current);
        const selectedDocumentIds = adapter.resolveSelection({
          documentOrder: nextOrder,
          localUploadBackendDocumentIds,
        });
        if (selectedDocumentIds) {
          setSelectedDocumentIds(selectedDocumentIds);
        }

        const previewOpened = await adapter.openPreviewBuffer({
          file,
          fileName: file.name,
          viewerDocumentId: tempId,
        });
        if (previewOpened) {
          uploadLocalDocument({
            failureDescriptionPrefix:
              "The PDF is viewable locally, but backend upload failed.",
            file,
            projectId: targetProjectId,
            viewerDocumentId: tempId,
          });
          return;
        }

        return;
      } catch (error) {
        forgetLocalUploadDraft(tempId);
        adapter.removePreview(tempId);
        const nextSelectedDocumentIds = adapter.resolveSelection({
          localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
            localUploadDraftsRef.current,
          ),
        });
        if (nextSelectedDocumentIds) {
          setSelectedDocumentIds(nextSelectedDocumentIds);
        }
        toast.error("Failed to open PDF", {
          description:
            error instanceof Error ? error.message : "Unable to open the PDF.",
        });
      }
    },
    [
      adapter,
      ensureUploadProject,
      forgetLocalUploadDraft,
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
      if (uploadDocumentMutation.isPendingForTempId(viewerDocumentId)) {
        return;
      }
      uploadLocalDocument({
        file: draft.file,
        projectId: draft.projectId,
        viewerDocumentId,
      });
    },
    [localUploadDraftsRef, uploadDocumentMutation, uploadLocalDocument],
  );

  return { openLocalDocument, retryUpload };
}
