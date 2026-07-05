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
} from "@/sections/chat/run/chat-submit-anchor";
import type { ChatRunResultOwnership } from "@/sections/chat/run/chat-run-lifecycle";

type CreateSubmittedChatAnchorInput = {
  ownership: ChatRunResultOwnership;
  submitAnchor: SubmitAnchorPlan;
};

type CreateSubmittedChatAnchorVariables = {
  documentId: string;
  ownership: ChatRunResultOwnership;
  payload: DocumentChatAnchorCreate;
};

export function useChatAnchorActions() {
  const queryClient = useQueryClient();

  const { isPending: isCreatingAnchor, mutate: createSubmittedAnchor } =
    useMutation<
      DocumentChatAnchorRead,
      Error,
      CreateSubmittedChatAnchorVariables
    >({
      mutationFn: ({ documentId, ownership, payload }) =>
        createDocumentChatAnchor(ownership.scope.apiUrl, documentId, payload),
      onError: (error, variables) => {
        if (!variables.ownership.canApplyResult()) {
          return;
        }
        logApiError("Failed to create chat anchor", error);
        toast.warning("Chat anchor was not saved", {
          description: error.message || "Unable to create chat anchor.",
        });
      },
      onSuccess: (anchor, variables) => {
        if (!variables.ownership.canApplyResult()) {
          return;
        }
        if (
          anchor.document_id !== variables.documentId ||
          anchor.thread_id !== variables.ownership.scope.threadId
        ) {
          return;
        }
        queryClient.setQueryData<DocumentChatAnchorRead[]>(
          queryKeys.documentChatAnchors(
            variables.ownership.scope.apiUrl,
            variables.documentId,
          ),
          (anchors) => upsertChatAnchorInDocument(anchors, anchor),
        );
      },
      onSettled: (_anchor, _error, variables) => {
        variables.ownership.dispose?.();
      },
    });

  const createAnchorForSubmittedMessage = useCallback(
    ({ ownership, submitAnchor }: CreateSubmittedChatAnchorInput) => {
      createSubmittedAnchor({
        documentId: submitAnchor.documentId,
        ownership,
        payload: createSubmittedAnchorPayload(
          submitAnchor,
          ownership.scope.threadId,
        ),
      });
    },
    [createSubmittedAnchor],
  );

  return {
    createAnchorForSubmittedMessage,
    isCreatingAnchor,
  };
}
