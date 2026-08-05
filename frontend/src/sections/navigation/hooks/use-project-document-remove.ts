"use client";

import { useCallback } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { toDestructiveChatCommandError } from "@/lib/chat/command-errors";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import {
  removeProjectDocumentWithCache,
  type RemoveProjectDocumentRequest,
} from "@/sections/navigation/remove-project-document";

export function useProjectDocumentRemove({
  apiUrl,
  closeDocument,
  getViewerSnapshot,
}: {
  apiUrl: string;
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
}) {
  const queryClient = useQueryClient();
  const { isPending, mutateAsync, variables } = useMutation<
    void,
    Error,
    RemoveProjectDocumentRequest
  >({
    mutationKey: mutationKeys.removeProjectDocument(apiUrl),
    mutationFn: (request) =>
      removeProjectDocumentWithCache({
        closeDocument,
        getViewerSnapshot,
        queryClient,
        request,
      }),
    onError: (error) => {
      const commandError = toDestructiveChatCommandError(error);
      logApiError("Failed to remove project document", commandError);
      toast.error("Could not remove document", {
        description: commandError.message,
      });
    },
    onSuccess: (_result, request) => {
      toast.success("Document removed", {
        description: `${request.documentTitle} was removed from this project.`,
      });
    },
  });

  const removeDocument = useCallback(
    (request: RemoveProjectDocumentRequest) => mutateAsync(request),
    [mutateAsync],
  );

  return {
    removeDocument,
    removingDocumentId: isPending ? (variables?.documentId ?? null) : null,
  };
}
