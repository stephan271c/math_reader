"use client";

import { useCallback, useEffect, useMemo, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  editChatMessage,
  rerunChatMessage,
  streamChatRun,
  type ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { createSubmitAnchorPlan } from "@/sections/chat/run/chat-submit-anchor";
import {
  runChatStream,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/run/chat-stream-runner";
import {
  sameChatRunScope,
  createVisibleChatRunResultOwnership,
  type ActiveChatRunStreamOwnership,
  type ChatRunStreamOwnership,
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import { useActiveChatRun } from "@/sections/chat/run/active-chat-run";
import { useChatAnchorActions } from "@/sections/chat/run/chat-anchor-actions";
import { useFirstThreadSubmit } from "@/sections/chat/run/first-thread-submit";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/messages/chat-message-cache";
import {
  appendOrReplaceHumanMessage,
  planEditMessages,
  planRerunMessages,
  prepareSubmittedHumanMessage,
} from "@/sections/chat/messages/chat-message-transforms";

export type ChatActions = {
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
  ) => void;
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  rerun: (assistantMessageId: string, context: ChatRunContext) => void;
  startNewChat: () => void;
  stop: () => void;
  submit: (humanMessage: Message, context: ChatRunContext) => void;
};

export type UseChatActionsOptions = {
  apiUrl: string;
  captureWorkspaceState?: () => ChatThreadWorkspaceStateUpdateForApi | null;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  requestThreadNavigation: (threadId: string | null) => void;
  threadId: string | null;
};

const EMPTY_MESSAGES: Message[] = [];

export function useChatActions({
  apiUrl,
  captureWorkspaceState,
  onRestoreSubmittedText,
  projectId,
  requestThreadNavigation,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const routeScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: threadId ?? null }),
    [apiUrl, projectId, threadId],
  );
  const routeScopeRef = useLatestRef(routeScope);
  const queryClient = useQueryClient();
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const {
    activeRun,
    abortRun,
    abortCurrentRunUnlessScope,
    createActiveRunStreamOwnership,
    failRun,
    finishRun,
    startRun,
  } = useActiveChatRun();
  const { createAnchorForSubmittedMessage } = useChatAnchorActions();

  const requestThreadNavigationSafely = useCallback(
    (nextThreadId: string | null) => {
      try {
        requestThreadNavigation(nextThreadId);
      } catch {
        // Navigation cancellation should not surface as a chat failure.
      }
    },
    [requestThreadNavigation],
  );

  const runStream = useCallback(
    async (options: {
      context: ChatRunContext;
      ownership: ChatRunStreamOwnership;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
    }) => {
      const { context, ownership, request, rollbackMessages } = options;
      if (!ownership.canApplyResult()) {
        return null;
      }

      try {
        await runChatStream({
          context,
          ownership,
          pdfContextSnapshots: lastSentPdfContextByThread.current,
          queryClient,
          request,
          rollbackMessages,
        });
        return null;
      } catch (error) {
        if (!ownership.canApplyResult()) {
          return null;
        }
        const nextError = toError(error);
        logApiError("Chat request failed", error);
        return nextError;
      }
    },
    [queryClient],
  );

  const runVisibleStream = useCallback(
    async (options: {
      context: ChatRunContext;
      ownership: ActiveChatRunStreamOwnership;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
    }) => {
      const streamError = await runStream(options);
      if (!options.ownership.canApplyResult()) {
        return streamError;
      }
      if (streamError === null) {
        finishRun(options.ownership.run);
      } else {
        failRun(options.ownership.run, streamError);
      }
      return streamError;
    },
    [failRun, finishRun, runStream],
  );

  const firstThreadSubmit = useFirstThreadSubmit({
    apiUrl,
    captureWorkspaceState,
    createAnchorForSubmittedMessage,
    onRestoreSubmittedText,
    projectId,
    queryClient,
    requestThreadNavigation: requestThreadNavigationSafely,
    runStream,
    visibleScope: routeScope,
    visibleScopeRef: routeScopeRef,
  });
  const {
    cleanupFirstThreadScope,
    detachVisibleFirstThreadSurface,
    stopFirstThreadAttempt,
    stopVisibleFirstThreadRun,
    submitFirstThread,
    visibleFirstThreadDraft,
    visibleFirstThreadRun,
  } = firstThreadSubmit;
  const displayThreadId = threadId ?? null;
  const displayScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: displayThreadId }),
    [apiUrl, displayThreadId, projectId],
  );
  const displayScopeRef = useLatestRef(displayScope);
  const shouldFetchMessagesForRoute = Boolean(threadId);
  const messagesQuery = useThreadMessages(apiUrl, displayThreadId ?? "", {
    enabled: shouldFetchMessagesForRoute,
  });
  const visibleRun = useMemo(
    () =>
      activeRun && sameChatRunScope(activeRun.scope, displayScope)
        ? activeRun
        : (visibleFirstThreadRun?.run ?? null),
    [activeRun, displayScope, visibleFirstThreadRun],
  );

  const messages = useMemo(() => {
    if (displayThreadId) {
      return (
        messagesQuery.data ??
        visibleFirstThreadDraft?.messages ??
        EMPTY_MESSAGES
      );
    }
    return visibleFirstThreadDraft?.messages ?? EMPTY_MESSAGES;
  }, [displayThreadId, messagesQuery.data, visibleFirstThreadDraft]);

  const error =
    visibleRun?.error ??
    visibleFirstThreadDraft?.error ??
    (shouldFetchMessagesForRoute ? (messagesQuery.error ?? null) : null);
  const isLoading =
    (visibleRun !== null &&
      visibleRun.error === null &&
      !visibleRun.releaseState.released) ||
    (visibleFirstThreadDraft?.isLoading ?? false);

  const startNewChat = useCallback(() => {
    detachVisibleFirstThreadSurface();
    if (displayThreadId) {
      if (visibleRun && !visibleFirstThreadRun) {
        abortRun(visibleRun);
      }
      requestThreadNavigationSafely(null);
      return;
    }
    if (visibleRun && !visibleFirstThreadRun) {
      abortRun(visibleRun);
    }
  }, [
    abortRun,
    detachVisibleFirstThreadSurface,
    displayThreadId,
    requestThreadNavigationSafely,
    visibleFirstThreadRun,
    visibleRun,
  ]);

  useEffect(() => {
    const cleanupScope = routeScope;
    const pdfContextSnapshots = lastSentPdfContextByThread.current;

    return () => {
      const currentScope = routeScopeRef.current;
      if (sameChatRunScope(cleanupScope, currentScope)) {
        return;
      }

      if (
        cleanupScope.apiUrl !== currentScope.apiUrl ||
        cleanupScope.projectId !== currentScope.projectId
      ) {
        pdfContextSnapshots.clear();
      }

      abortCurrentRunUnlessScope(currentScope);
      cleanupFirstThreadScope({ cleanupScope });
    };
  }, [
    abortCurrentRunUnlessScope,
    cleanupFirstThreadScope,
    routeScope,
    routeScopeRef,
  ]);

  const stop = useCallback(() => {
    if (
      !displayThreadId &&
      visibleFirstThreadDraft &&
      stopFirstThreadAttempt()
    ) {
      return;
    }

    const runToStop = visibleRun ?? activeRun;
    if (visibleFirstThreadRun) {
      stopVisibleFirstThreadRun({ restoreSubmittedText: true });
      return;
    }
    if (runToStop) {
      const stoppedRun = abortRun(runToStop, { userStop: true });
      if (visibleRun && stoppedRun) {
        return;
      }
    }

    stopFirstThreadAttempt();
  }, [
    activeRun,
    abortRun,
    displayThreadId,
    stopFirstThreadAttempt,
    stopVisibleFirstThreadRun,
    visibleFirstThreadDraft,
    visibleFirstThreadRun,
    visibleRun,
  ]);

  const submit = useCallback(
    (humanMessage: Message, context: ChatRunContext) => {
      const submitPlan = prepareSubmittedHumanMessage(humanMessage);
      if (!submitPlan) {
        return;
      }
      if (!projectId) {
        throw new Error("Cannot submit chat run: active project is required.");
      }

      const submitAnchor = createSubmitAnchorPlan(
        submitPlan.humanMessage,
        context,
      );

      const concreteThreadId = displayThreadId;
      if (concreteThreadId) {
        if (visibleFirstThreadRun && isLoading) {
          return;
        }
        if (visibleFirstThreadRun?.run.releaseState.released) {
          stopVisibleFirstThreadRun({ restoreSubmittedText: false });
        }
        const runScope: ThreadChatRunScope = {
          apiUrl,
          projectId,
          threadId: concreteThreadId,
        };
        const run = startRun(runScope, {
          onUserStop: () => {
            onRestoreSubmittedText?.(submitPlan.trimmedMessage);
          },
        });
        const streamOwnership = createActiveRunStreamOwnership(run);
        const anchorOwnership = createVisibleChatRunResultOwnership(
          streamOwnership.scope,
          displayScopeRef,
        );
        patchThreadMessages(
          queryClient,
          apiUrl,
          concreteThreadId,
          (currentMessages) =>
            appendOrReplaceHumanMessage(
              currentMessages,
              submitPlan.humanMessage,
            ),
        );
        if (
          submitAnchor &&
          streamOwnership.canApplyResult() &&
          anchorOwnership.canApplyResult() &&
          !streamOwnership.signal.aborted
        ) {
          createAnchorForSubmittedMessage({
            ownership: anchorOwnership,
            submitAnchor,
          });
        }
        void runVisibleStream({
          context,
          ownership: streamOwnership,
          request: (nextContext, signal) =>
            streamChatRun(
              apiUrl,
              concreteThreadId,
              submitPlan.trimmedMessage,
              nextContext,
              submitPlan.humanMessage.id,
              signal,
            ),
        });
        return;
      }

      submitFirstThread({
        context,
        submitAnchor,
        submitPlan,
      });
    },
    [
      apiUrl,
      createActiveRunStreamOwnership,
      createAnchorForSubmittedMessage,
      displayScopeRef,
      displayThreadId,
      isLoading,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      runVisibleStream,
      startRun,
      stopVisibleFirstThreadRun,
      submitFirstThread,
      visibleFirstThreadRun,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      const concreteThreadId = displayThreadId;
      if (!concreteThreadId || isLoading) return;

      const runScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: concreteThreadId,
      };
      const rerunPlan = planRerunMessages(messages, assistantMessageId);
      const run = startRun(runScope);
      const ownership = createActiveRunStreamOwnership(run);
      setThreadMessages(
        queryClient,
        apiUrl,
        concreteThreadId,
        rerunPlan.nextMessages,
      );
      void runVisibleStream({
        context,
        ownership,
        request: (nextContext, signal) =>
          rerunChatMessage(
            apiUrl,
            concreteThreadId,
            assistantMessageId,
            nextContext,
            signal,
          ),
        rollbackMessages: rerunPlan.rollbackMessages,
      });
    },
    [
      apiUrl,
      createActiveRunStreamOwnership,
      displayThreadId,
      isLoading,
      messages,
      projectId,
      queryClient,
      runVisibleStream,
      startRun,
    ],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      const concreteThreadId = displayThreadId;
      if (!concreteThreadId || isLoading) return;
      const editPlan = planEditMessages(messages, humanMessageId, message);
      if (!editPlan) return;
      const runScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: concreteThreadId,
      };
      const run = startRun(runScope);
      const ownership = createActiveRunStreamOwnership(run);
      setThreadMessages(
        queryClient,
        apiUrl,
        concreteThreadId,
        editPlan.nextMessages,
      );
      void runVisibleStream({
        context,
        ownership,
        request: (nextContext, signal) =>
          editChatMessage(
            apiUrl,
            concreteThreadId,
            humanMessageId,
            editPlan.trimmedMessage,
            nextContext,
            signal,
          ),
        rollbackMessages: editPlan.rollbackMessages,
      });
    },
    [
      apiUrl,
      createActiveRunStreamOwnership,
      displayThreadId,
      isLoading,
      messages,
      projectId,
      queryClient,
      runVisibleStream,
      startRun,
    ],
  );

  return useMemo(
    () => ({
      edit,
      error,
      isLoading,
      messages,
      rerun,
      startNewChat,
      stop,
      submit,
    }),
    [edit, error, isLoading, messages, rerun, startNewChat, stop, submit],
  );
}
