"use client";

import { useCallback, useEffect, useMemo, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  editChatMessage,
  rerunChatMessage,
  streamChatRun,
} from "@/lib/chat-api";
import type { FirstThreadWorkspaceHandoff } from "@/lib/thread-workspace-state";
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
  type ChatRunAdmission,
  type ChatRunStreamOwnership,
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import { useChatRunRegistry } from "@/sections/chat/run/active-chat-run";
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
  resetNoThreadDraft: () => void;
  startNewChat: () => void;
  stop: () => void;
  submit: (humanMessage: Message, context: ChatRunContext) => void;
};

export type UseChatActionsOptions = {
  apiUrl: string;
  captureWorkspaceHandoff?: () => FirstThreadWorkspaceHandoff | null;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  requestThreadNavigation: (threadId: string | null) => void;
  threadId: string | null;
};

const EMPTY_MESSAGES: Message[] = [];

export function useChatActions({
  apiUrl,
  captureWorkspaceHandoff,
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
    abortRun,
    admitThreadRun,
    createRunResultOwnership,
    createRunStreamOwnership,
    failRun,
    finishRun,
    visibleRunForScope,
  } = useChatRunRegistry();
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
      admission: ChatRunAdmission;
      context: ChatRunContext;
      ownership: ChatRunStreamOwnership;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
    }) => {
      const streamError = await runStream(options);
      if (!options.ownership.canApplyResult()) {
        return streamError;
      }
      if (streamError === null) {
        finishRun(options.admission);
      } else {
        failRun(options.admission, streamError);
      }
      return streamError;
    },
    [failRun, finishRun, runStream],
  );

  const firstThreadSubmit = useFirstThreadSubmit({
    admitThreadRun,
    apiUrl,
    captureWorkspaceHandoff,
    createAnchorForSubmittedMessage,
    createRunResultOwnership,
    createRunStreamOwnership,
    failRun,
    finishRun,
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
    submitFirstThread,
    visibleDurableFirstThreadDisplayAttachment,
    visibleFirstThreadDraft,
  } = firstThreadSubmit;
  const displayThreadId =
    threadId ?? visibleDurableFirstThreadDisplayAttachment?.threadId ?? null;
  const displayScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: displayThreadId }),
    [apiUrl, displayThreadId, projectId],
  );
  const shouldFetchMessagesForRoute = Boolean(threadId);
  const messagesQuery = useThreadMessages(apiUrl, displayThreadId ?? "", {
    enabled: shouldFetchMessagesForRoute,
  });
  const visibleRun = useMemo(
    () => visibleRunForScope(displayScope),
    [displayScope, visibleRunForScope],
  );

  const messages = useMemo(() => {
    if (displayThreadId) {
      return messagesQuery.data ?? EMPTY_MESSAGES;
    }
    return visibleFirstThreadDraft?.messages ?? EMPTY_MESSAGES;
  }, [displayThreadId, messagesQuery.data, visibleFirstThreadDraft]);

  const error =
    visibleRun?.error ??
    (displayThreadId ? null : (visibleFirstThreadDraft?.error ?? null)) ??
    (shouldFetchMessagesForRoute ? (messagesQuery.error ?? null) : null);
  const isLoading =
    (visibleRun !== null && visibleRun.lifecycle === "streaming") ||
    (!displayThreadId && (visibleFirstThreadDraft?.isLoading ?? false));

  const resetNoThreadDraft = useCallback(() => {
    detachVisibleFirstThreadSurface();
  }, [detachVisibleFirstThreadSurface]);

  const startNewChat = useCallback(() => {
    resetNoThreadDraft();
    if (threadId) {
      requestThreadNavigationSafely(null);
    }
  }, [requestThreadNavigationSafely, resetNoThreadDraft, threadId]);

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

      cleanupFirstThreadScope({ cleanupScope });
    };
  }, [cleanupFirstThreadScope, routeScope, routeScopeRef]);

  const stop = useCallback(() => {
    if (
      !displayThreadId &&
      visibleFirstThreadDraft &&
      stopFirstThreadAttempt()
    ) {
      return;
    }

    if (visibleRun) {
      abortRun(visibleRun.runId, { userStop: true });
      return;
    }

    stopFirstThreadAttempt();
  }, [
    abortRun,
    displayThreadId,
    stopFirstThreadAttempt,
    visibleFirstThreadDraft,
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
        if (visibleRun?.blocksSameThreadSubmit && isLoading) {
          return;
        }
        const runScope: ThreadChatRunScope = {
          apiUrl,
          projectId,
          threadId: concreteThreadId,
        };
        const admission = admitThreadRun(runScope, {
          humanMessageId: submitPlan.humanMessage.id,
          onUserStop: () => {
            onRestoreSubmittedText?.(submitPlan.trimmedMessage);
          },
        });
        const streamOwnership = createRunStreamOwnership(admission);
        const anchorOwnership = createRunResultOwnership(admission);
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
          anchorOwnership.canApplyResult() &&
          !streamOwnership.signal.aborted
        ) {
          createAnchorForSubmittedMessage({
            ownership: anchorOwnership,
            submitAnchor,
          });
        }
        void runVisibleStream({
          admission,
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
      createRunResultOwnership,
      createRunStreamOwnership,
      createAnchorForSubmittedMessage,
      displayThreadId,
      isLoading,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      runVisibleStream,
      admitThreadRun,
      submitFirstThread,
      visibleRun,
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
      const admission = admitThreadRun(runScope, {
        assistantMessageId,
      });
      const ownership = createRunStreamOwnership(admission);
      setThreadMessages(
        queryClient,
        apiUrl,
        concreteThreadId,
        rerunPlan.nextMessages,
      );
      void runVisibleStream({
        admission,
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
      createRunStreamOwnership,
      displayThreadId,
      isLoading,
      messages,
      projectId,
      queryClient,
      runVisibleStream,
      admitThreadRun,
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
      const admission = admitThreadRun(runScope, {
        humanMessageId,
      });
      const ownership = createRunStreamOwnership(admission);
      setThreadMessages(
        queryClient,
        apiUrl,
        concreteThreadId,
        editPlan.nextMessages,
      );
      void runVisibleStream({
        admission,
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
      createRunStreamOwnership,
      displayThreadId,
      isLoading,
      messages,
      projectId,
      queryClient,
      runVisibleStream,
      admitThreadRun,
    ],
  );

  return useMemo(
    () => ({
      edit,
      error,
      isLoading,
      messages,
      rerun,
      resetNoThreadDraft,
      startNewChat,
      stop,
      submit,
    }),
    [
      edit,
      error,
      isLoading,
      messages,
      rerun,
      resetNoThreadDraft,
      startNewChat,
      stop,
      submit,
    ],
  );
}
