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
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { createSubmitAnchorPlan } from "@/sections/chat/api/chat-submit-anchor";
import {
  runChatStream,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/api/chat-stream-runner";
import {
  sameChatRunScope,
  useActiveChatRun,
  type ActiveThreadChatRun,
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/hooks/use-active-chat-run";
import { useChatAnchorActions } from "@/sections/chat/hooks/use-chat-anchor-actions";
import { useFirstThreadSubmit } from "@/sections/chat/hooks/use-first-thread-submit";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/cache/chat-message-cache";
import {
  appendOrReplaceHumanMessage,
  planEditMessages,
  planRerunMessages,
  prepareSubmittedHumanMessage,
} from "@/sections/chat/transforms/chat-message-transforms";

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
  stop: () => void;
  submit: (humanMessage: Message, context: ChatRunContext) => void;
};

export type UseChatActionsOptions = {
  apiUrl: string;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  threadId: string | null;
  setThreadId: (threadId: string | null) => Promise<unknown>;
};

type ChatRunStopDisposition = {
  controller: AbortController;
  kind: "concrete-thread-submit";
  restoreText: string;
  scope: ThreadChatRunScope;
};

const EMPTY_MESSAGES: Message[] = [];

export function useChatActions({
  apiUrl,
  onRestoreSubmittedText,
  projectId,
  setThreadId,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const visibleScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: threadId ?? null }),
    [apiUrl, projectId, threadId],
  );
  const visibleScopeRef = useLatestRef(visibleScope);
  const queryClient = useQueryClient();
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const activeRunStopDispositionRef = useRef<ChatRunStopDisposition | null>(
    null,
  );
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const {
    activeRun,
    abortRun,
    abortCurrentRunUnlessScope,
    failRun,
    finishRun,
    isRunCurrent,
    startRun,
    visibleRun,
  } = useActiveChatRun({ visibleScope });
  const { createAnchorForSubmittedMessage } = useChatAnchorActions();

  const requestThreadNavigation = useCallback(
    (nextThreadId: string | null) => {
      try {
        void setThreadId(nextThreadId).catch(() => {});
      } catch {
        // Navigation cancellation should not surface as a chat failure.
      }
    },
    [setThreadId],
  );

  const canHandleVisibleAnchorResult = useCallback(
    (scope: ThreadChatRunScope) => () =>
      sameChatRunScope(visibleScopeRef.current, scope),
    [visibleScopeRef],
  );

  const setConcreteSubmitStopDisposition = useCallback(
    (run: ActiveThreadChatRun, restoreText: string) => {
      activeRunStopDispositionRef.current = {
        controller: run.controller,
        kind: "concrete-thread-submit",
        restoreText,
        scope: run.scope,
      };
    },
    [],
  );

  const clearActiveRunStopDisposition = useCallback(() => {
    activeRunStopDispositionRef.current = null;
  }, []);

  const runStream = useCallback(
    async (options: {
      context: ChatRunContext;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
      run: ActiveThreadChatRun;
    }) => {
      const { context, request, rollbackMessages, run } = options;
      if (!isRunCurrent(run)) {
        return null;
      }
      const { apiUrl, projectId, threadId } = run.scope;

      try {
        await runChatStream({
          apiUrl,
          context,
          isCurrentRun: () => isRunCurrent(run),
          pdfContextSnapshots: lastSentPdfContextByThread.current,
          projectId,
          queryClient,
          request,
          rollbackMessages,
          signal: run.controller.signal,
          threadId,
        });
        finishRun(run);
        return null;
      } catch (error) {
        if (!isRunCurrent(run)) {
          return null;
        }
        const nextError = toError(error);
        logApiError("Chat request failed", error);
        failRun(run, nextError);
        return nextError;
      }
    },
    [failRun, finishRun, isRunCurrent, queryClient],
  );

  const firstThreadSubmit = useFirstThreadSubmit({
    apiUrl,
    createAnchorForSubmittedMessage,
    isRunCurrent,
    onRestoreSubmittedText,
    projectId,
    queryClient,
    requestThreadNavigation,
    runStream,
    startRun,
    visibleScope,
    visibleScopeRef,
  });
  const {
    cleanupFirstThreadScope,
    releaseFirstThreadRunOwnership,
    stopFirstThreadRun,
    stopPendingFirstThreadRequest,
    submitFirstThread,
    visibleFirstThreadDraft,
  } = firstThreadSubmit;

  const messages = useMemo(() => {
    if (threadId) {
      return messagesQuery.data ?? EMPTY_MESSAGES;
    }
    return visibleFirstThreadDraft?.messages ?? EMPTY_MESSAGES;
  }, [messagesQuery.data, threadId, visibleFirstThreadDraft]);

  const error =
    visibleRun?.error ??
    visibleFirstThreadDraft?.error ??
    (threadId ? (messagesQuery.error ?? null) : null);
  const isLoading =
    (visibleRun !== null && visibleRun.error === null) ||
    (visibleFirstThreadDraft?.isLoading ?? false);

  useEffect(() => {
    const cleanupScope = visibleScope;
    const pdfContextSnapshots = lastSentPdfContextByThread.current;

    return () => {
      const currentScope = visibleScopeRef.current;
      if (sameChatRunScope(cleanupScope, currentScope)) {
        return;
      }

      if (
        cleanupScope.apiUrl !== currentScope.apiUrl ||
        cleanupScope.projectId !== currentScope.projectId
      ) {
        pdfContextSnapshots.clear();
      }

      const stoppedRun = abortCurrentRunUnlessScope(currentScope);
      cleanupFirstThreadScope({ cleanupScope, stoppedRun });
    };
  }, [
    abortCurrentRunUnlessScope,
    cleanupFirstThreadScope,
    visibleScope,
    visibleScopeRef,
  ]);

  const stop = useCallback(() => {
    const runToStop = visibleRun ?? activeRun;
    if (runToStop) {
      if (stopFirstThreadRun(runToStop, abortRun)) {
        return;
      }

      const stopDisposition = activeRunStopDispositionRef.current;
      const ownsStopDisposition =
        stopDisposition?.controller === runToStop.controller &&
        sameChatRunScope(stopDisposition.scope, runToStop.scope);

      if (
        ownsStopDisposition &&
        stopDisposition.kind === "concrete-thread-submit"
      ) {
        const stoppedRun = abortRun(runToStop);
        if (!stoppedRun) {
          return;
        }
        activeRunStopDispositionRef.current = null;
        onRestoreSubmittedText?.(stopDisposition.restoreText);
        return;
      }

      const stoppedRun = abortRun(runToStop);
      releaseFirstThreadRunOwnership(stoppedRun);
      if (visibleRun) {
        return;
      }
    }

    stopPendingFirstThreadRequest();
  }, [
    activeRun,
    abortRun,
    onRestoreSubmittedText,
    releaseFirstThreadRunOwnership,
    stopFirstThreadRun,
    stopPendingFirstThreadRequest,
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

      if (threadId) {
        const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
        const { run, supersededRun } = startRun(runScope);
        releaseFirstThreadRunOwnership(supersededRun);
        setConcreteSubmitStopDisposition(run, submitPlan.trimmedMessage);
        patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
          appendOrReplaceHumanMessage(currentMessages, submitPlan.humanMessage),
        );
        if (
          submitAnchor &&
          isRunCurrent(run) &&
          sameChatRunScope(visibleScopeRef.current, run.scope) &&
          !run.controller.signal.aborted
        ) {
          createAnchorForSubmittedMessage({
            canHandleResult: canHandleVisibleAnchorResult(run.scope),
            scope: run.scope,
            submitAnchor,
          });
        }
        void runStream({
          context,
          request: (nextContext, signal) =>
            streamChatRun(
              apiUrl,
              threadId,
              submitPlan.trimmedMessage,
              nextContext,
              submitPlan.humanMessage.id,
              signal,
            ),
          run,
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
      canHandleVisibleAnchorResult,
      createAnchorForSubmittedMessage,
      isRunCurrent,
      projectId,
      queryClient,
      releaseFirstThreadRunOwnership,
      runStream,
      setConcreteSubmitStopDisposition,
      startRun,
      submitFirstThread,
      threadId,
      visibleScopeRef,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;

      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
      const rerunPlan = planRerunMessages(messages, assistantMessageId);
      const { run, supersededRun } = startRun(runScope);
      releaseFirstThreadRunOwnership(supersededRun);
      clearActiveRunStopDisposition();
      setThreadMessages(queryClient, apiUrl, threadId, rerunPlan.nextMessages);
      void runStream({
        context,
        request: (nextContext, signal) =>
          rerunChatMessage(
            apiUrl,
            threadId,
            assistantMessageId,
            nextContext,
            signal,
          ),
        rollbackMessages: rerunPlan.rollbackMessages,
        run,
      });
    },
    [
      apiUrl,
      isLoading,
      messages,
      projectId,
      queryClient,
      clearActiveRunStopDisposition,
      releaseFirstThreadRunOwnership,
      runStream,
      startRun,
      threadId,
    ],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const editPlan = planEditMessages(messages, humanMessageId, message);
      if (!editPlan) return;
      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
      const { run, supersededRun } = startRun(runScope);
      releaseFirstThreadRunOwnership(supersededRun);
      clearActiveRunStopDisposition();
      setThreadMessages(queryClient, apiUrl, threadId, editPlan.nextMessages);
      void runStream({
        context,
        request: (nextContext, signal) =>
          editChatMessage(
            apiUrl,
            threadId,
            humanMessageId,
            editPlan.trimmedMessage,
            nextContext,
            signal,
          ),
        rollbackMessages: editPlan.rollbackMessages,
        run,
      });
    },
    [
      apiUrl,
      isLoading,
      messages,
      projectId,
      queryClient,
      clearActiveRunStopDisposition,
      releaseFirstThreadRunOwnership,
      runStream,
      startRun,
      threadId,
    ],
  );

  return useMemo(
    () => ({
      edit,
      error,
      isLoading,
      messages,
      rerun,
      stop,
      submit,
    }),
    [edit, error, isLoading, messages, rerun, stop, submit],
  );
}
