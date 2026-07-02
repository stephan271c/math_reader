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
import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  createSubmittedAnchorPayload,
  type SubmitAnchorPlan,
} from "@/sections/chat/api/chat-submit-anchor";

type VisibleChatAnchorScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

type SubmittedChatAnchorScope = {
  apiUrl: string;
  projectId: string;
  threadId: string;
};

type CreateSubmittedChatAnchorInput = {
  scope: SubmittedChatAnchorScope;
  submitAnchor: SubmitAnchorPlan;
};

type CreateSubmittedChatAnchorVariables = {
  documentId: string;
  payload: DocumentChatAnchorCreate;
  scope: SubmittedChatAnchorScope;
};

type SubmittedScopeCurrentCheck = (scope: SubmittedChatAnchorScope) => boolean;

function sameVisibleScope(
  left: VisibleChatAnchorScope,
  right: SubmittedChatAnchorScope,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

export function useChatAnchorActions({
  isSubmittedScopeCurrent,
  visibleScope,
}: {
  isSubmittedScopeCurrent?: SubmittedScopeCurrentCheck;
  visibleScope: VisibleChatAnchorScope;
}) {
  const queryClient = useQueryClient();
  const visibleScopeRef = useLatestRef(visibleScope);
  const isSubmittedScopeCurrentRef = useLatestRef(isSubmittedScopeCurrent);

  const canHandleSubmittedScope = useCallback(
    (scope: SubmittedChatAnchorScope) => {
      const customCurrentCheck = isSubmittedScopeCurrentRef.current;
      if (customCurrentCheck) {
        return customCurrentCheck(scope);
      }
      return sameVisibleScope(visibleScopeRef.current, scope);
    },
    [isSubmittedScopeCurrentRef, visibleScopeRef],
  );

  const { isPending: isCreatingAnchor, mutate: createSubmittedAnchor } =
    useMutation<
      DocumentChatAnchorRead,
      Error,
      CreateSubmittedChatAnchorVariables
    >({
    mutationFn: ({ documentId, payload, scope }) =>
      createDocumentChatAnchor(scope.apiUrl, documentId, payload),
    onError: (error, variables) => {
      if (!canHandleSubmittedScope(variables.scope)) {
        return;
      }
      logApiError("Failed to create chat anchor", error);
      toast.warning("Chat anchor was not saved", {
        description: error.message || "Unable to create chat anchor.",
      });
    },
    onSuccess: (anchor, variables) => {
      if (!canHandleSubmittedScope(variables.scope)) {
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
    ({ scope, submitAnchor }: CreateSubmittedChatAnchorInput) => {
      createSubmittedAnchor({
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
