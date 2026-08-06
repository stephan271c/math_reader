"use client";

import { useCallback } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { toDestructiveChatCommandError } from "@/lib/chat/command-errors";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import {
  removeProjectDocumentWithCache,
  type RemoveProjectDocumentRequest,
} from "@/sections/navigation/remove-project-document";

function visibleScopeMatchesRequest(
  visibleScope: { apiUrl: string; projectId: string },
  request: RemoveProjectDocumentRequest,
): boolean {
  return (
    visibleScope.apiUrl === request.apiUrl &&
    visibleScope.projectId === request.projectId
  );
}

export function useProjectDocumentRemove({
  apiUrl,
  closeDocument,
  getViewerSnapshot,
  projectId,
}: {
  apiUrl: string;
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  projectId: string;
}) {
  const queryClient = useQueryClient();
  const latestVisibleScopeRef = useLatestRef({ apiUrl, projectId });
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
    onError: (error, request) => {
      if (!visibleScopeMatchesRequest(latestVisibleScopeRef.current, request)) {
        return;
      }
      const commandError = toDestructiveChatCommandError(error);
      logApiError("Failed to remove project document", commandError);
      toast.error("Could not remove document", {
        description: commandError.message,
      });
    },
    onSuccess: (_result, request) => {
      if (!visibleScopeMatchesRequest(latestVisibleScopeRef.current, request)) {
        return;
      }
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
    removingDocumentId:
      isPending &&
      variables &&
      visibleScopeMatchesRequest({ apiUrl, projectId }, variables)
        ? variables.documentId
        : null,
  };
}
