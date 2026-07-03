"use client";

import { useCallback } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  createDocumentChatAnchor,
  type DocumentChatAnchorCreate,
  type DocumentChatAnchorRead,
} from "@/lib/backend-api";
import { upsertChatAnchorInDocument } from "@/lib/chat-anchor-cache";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  createSubmittedAnchorPayload,
  type SubmitAnchorPlan,
} from "@/sections/chat/api/chat-submit-anchor";

type SubmittedChatAnchorScope = {
  apiUrl: string;
  projectId: string;
  threadId: string;
};

type CreateSubmittedChatAnchorInput = {
  canHandleResult: () => boolean;
  scope: SubmittedChatAnchorScope;
  submitAnchor: SubmitAnchorPlan;
};

type CreateSubmittedChatAnchorVariables = {
  canHandleResult: () => boolean;
  documentId: string;
  payload: DocumentChatAnchorCreate;
  scope: SubmittedChatAnchorScope;
};

export function useChatAnchorActions() {
  const queryClient = useQueryClient();

  const { isPending: isCreatingAnchor, mutate: createSubmittedAnchor } =
    useMutation<
      DocumentChatAnchorRead,
      Error,
      CreateSubmittedChatAnchorVariables
    >({
      mutationFn: ({ documentId, payload, scope }) =>
        createDocumentChatAnchor(scope.apiUrl, documentId, payload),
      onError: (error, variables) => {
        if (!variables.canHandleResult()) {
          return;
        }
        logApiError("Failed to create chat anchor", error);
        toast.warning("Chat anchor was not saved", {
          description: error.message || "Unable to create chat anchor.",
        });
      },
      onSuccess: (anchor, variables) => {
        if (!variables.canHandleResult()) {
          return;
        }
        if (
          anchor.document_id !== variables.documentId ||
          anchor.thread_id !== variables.scope.threadId
        ) {
          return;
        }
        queryClient.setQueryData<DocumentChatAnchorRead[]>(
          queryKeys.documentChatAnchors(
            variables.scope.apiUrl,
            variables.documentId,
          ),
          (anchors) => upsertChatAnchorInDocument(anchors, anchor),
        );
      },
    });

  const createAnchorForSubmittedMessage = useCallback(
    ({
      canHandleResult,
      scope,
      submitAnchor,
    }: CreateSubmittedChatAnchorInput) => {
      createSubmittedAnchor({
        canHandleResult,
        documentId: submitAnchor.documentId,
        payload: createSubmittedAnchorPayload(submitAnchor, scope.threadId),
        scope,
      });
    },
    [createSubmittedAnchor],
  );

  return {
    createAnchorForSubmittedMessage,
    isCreatingAnchor,
  };
}
