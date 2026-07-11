"use client";

import { useCallback, useLayoutEffect, useMemo } from "react";

import { useThreadMessages } from "@/hooks/use-server-state";
import type { ChatEditSelectionMutation } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type { ChatActionFocusRequest } from "@/sections/chat/run/chat-action-controller";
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
  messages: Message[];
  rerun: (assistantMessageId: string, context: ChatRunContext) => boolean;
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
  const routeScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: threadId ?? null }),
    [apiUrl, projectId, threadId],
  );
  const controller = useChatActionController();
  const controllerSnapshot = useChatActionControllerSnapshot();
  const isLoading = useIsThreadRunActive(threadId);
  const shouldFetchMessagesForRoute = Boolean(threadId);
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: shouldFetchMessagesForRoute,
  });
  const messages = messagesQuery.data ?? EMPTY_MESSAGES;

  useLayoutEffect(() => {
    controller.updateRouteScope(routeScope);
  }, [controller, routeScope]);

  const visibleActionError =
    controllerSnapshot.scopedError &&
    sameChatRunScope(controllerSnapshot.scopedError.scope, routeScope)
      ? controllerSnapshot.scopedError.error
      : null;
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
  const submit = useCallback<ChatActions["submit"]>(
    (message, context) => controller.trySubmit(message, context).accepted,
    [controller],
  );

  return useMemo(
    () => ({
      canStop: isLoading,
      draft: controllerSnapshot.draft,
      edit,
      error,
      focusRequest: controllerSnapshot.focusRequest,
      fork,
      isBusy: isLoading || hasPendingNewThread || hasPendingFork,
      isLoading,
      messages,
      rerun,
      resetForNewChat: controller.resetForNewChat,
      stop: controller.stopVisibleThread,
      submit,
      updateDraft: controller.updateDraft,
    }),
    [
      controller,
      controllerSnapshot.draft,
      controllerSnapshot.focusRequest,
      error,
      edit,
      fork,
      hasPendingFork,
      hasPendingNewThread,
      isLoading,
      messages,
      rerun,
      submit,
    ],
  );
}
