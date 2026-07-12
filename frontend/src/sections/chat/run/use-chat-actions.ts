"use client";

import { useCallback, useLayoutEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useThreadMessages } from "@/hooks/use-server-state";
import type { ChatEditSelectionMutation } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import { chatMessageTail } from "@/sections/chat/messages/chat-message-transforms";
import type {
  ChatActionFocusRequest,
  InterruptedChatResponse,
} from "@/sections/chat/run/chat-action-controller";
import {
  useChatActionController,
  useChatActionControllerSnapshot,
} from "@/sections/chat/run/chat-action-controller-context";
import {
  sameChatRunScope,
  type ChatRunScope,
} from "@/sections/chat/run/chat-run-transport";
import { useIsThreadRunActive } from "@/sections/chat/run/active-chat-run";

const EMPTY_MESSAGES: Message[] = [];

export type ChatActions = {
  canRetryResponse: boolean;
  draft: string;
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
    options?: { selectionMutation?: ChatEditSelectionMutation },
  ) => boolean;
  error: Error | null;
  focusRequest: ChatActionFocusRequest | null;
  fork: (assistantMessageId: string) => boolean;
  canStop: boolean;
  isBusy: boolean;
  isLoading: boolean;
  interruptedResponse: InterruptedChatResponse | null;
  messages: Message[];
  rerun: (assistantMessageId: string, context: ChatRunContext) => boolean;
  retryResponse: (humanMessageId: string, context: ChatRunContext) => boolean;
  resetForNewChat: () => void;
  stop: () => boolean;
  submit: (humanMessage: Message, context: ChatRunContext) => boolean;
  updateDraft: (text: string) => void;
};

export type UseChatActionsOptions = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export function useChatActions({
  apiUrl,
  projectId,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const routeScope: ChatRunScope = { apiUrl, projectId, threadId };
  const queryClient = useQueryClient();
  const controller = useChatActionController();
  const controllerSnapshot = useChatActionControllerSnapshot();
  const isLoading = useIsThreadRunActive(threadId);
  const shouldFetchMessagesForRoute = Boolean(threadId);
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: shouldFetchMessagesForRoute,
  });
  const messages = messagesQuery.data ?? EMPTY_MESSAGES;
  const tail = chatMessageTail(messages);

  useLayoutEffect(() => {
    controller.updateRouteScope({ apiUrl, projectId, threadId });
  }, [apiUrl, controller, projectId, threadId]);

  const visibleScopedFailure =
    controllerSnapshot.scopedError &&
    sameChatRunScope(controllerSnapshot.scopedError.scope, routeScope)
      ? controllerSnapshot.scopedError
      : null;
  const candidateInterruption =
    visibleScopedFailure?.kind === "interrupted" ? visibleScopedFailure : null;
  const messagesAreInvalidated = Boolean(
    threadId &&
    queryClient.getQueryState(queryKeys.threadMessages(apiUrl, threadId))
      ?.isInvalidated,
  );
  const interruptedResponse =
    candidateInterruption &&
    messagesAreInvalidated &&
    tail.human?.id === candidateInterruption.humanMessageId &&
    tail.assistant?.id === candidateInterruption.provisionalAssistantMessageId
      ? candidateInterruption
      : null;
  const canObserveCanonicalMessages = Boolean(
    threadId &&
    messagesQuery.data &&
    messagesQuery.dataUpdatedAt > 0 &&
    !isLoading &&
    !messagesAreInvalidated,
  );

  useLayoutEffect(() => {
    if (threadId && canObserveCanonicalMessages) {
      controller.observeCanonicalMessages(
        { apiUrl, projectId, threadId },
        messages,
      );
    }
  }, [
    apiUrl,
    canObserveCanonicalMessages,
    controller,
    messages,
    projectId,
    threadId,
  ]);

  const visibleActionError = visibleScopedFailure?.error ?? null;
  const error =
    visibleActionError ??
    (shouldFetchMessagesForRoute ? (messagesQuery.error ?? null) : null);
  const hasPendingNewThread = Boolean(
    controllerSnapshot.pendingNewThreadScope &&
    sameChatRunScope(controllerSnapshot.pendingNewThreadScope, routeScope),
  );
  const hasPendingFork = Boolean(
    controllerSnapshot.pendingForkScope &&
    sameChatRunScope(controllerSnapshot.pendingForkScope, routeScope),
  );
  const edit = useCallback<ChatActions["edit"]>(
    (messageId, text, context, options) =>
      controller.tryEdit(messageId, text, context, options).accepted,
    [controller],
  );
  const fork = useCallback<ChatActions["fork"]>(
    (assistantMessageId) => controller.tryFork(assistantMessageId).accepted,
    [controller],
  );
  const rerun = useCallback<ChatActions["rerun"]>(
    (messageId, context) => controller.tryRerun(messageId, context).accepted,
    [controller],
  );
  const canonicalTailIsRetryable = Boolean(
    canObserveCanonicalMessages && tail.human && !tail.assistant,
  );
  const canRetryResponse = Boolean(
    interruptedResponse || canonicalTailIsRetryable,
  );
  const retryResponse = useCallback<ChatActions["retryResponse"]>(
    (humanMessageId, context) =>
      controller.tryRetryResponse(humanMessageId, context, canRetryResponse)
        .accepted,
    [canRetryResponse, controller],
  );
  const submit = useCallback<ChatActions["submit"]>(
    (message, context) => controller.trySubmit(message, context).accepted,
    [controller],
  );
  return {
    canRetryResponse,
    canStop: isLoading,
    draft: controllerSnapshot.draft,
    edit,
    error,
    focusRequest: controllerSnapshot.focusRequest,
    fork,
    isBusy: isLoading || hasPendingNewThread || hasPendingFork,
    isLoading,
    interruptedResponse,
    messages,
    rerun,
    retryResponse,
    resetForNewChat: controller.resetForNewChat,
    stop: controller.stopVisibleThread,
    submit,
    updateDraft: controller.updateDraft,
  };
}
