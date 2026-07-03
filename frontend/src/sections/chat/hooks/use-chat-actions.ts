"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  createProjectChatThreadForApi,
  editChatMessage,
  rerunChatMessage,
  streamChatRun,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { upsertProjectThread } from "@/lib/thread-list-cache";
import { createSubmitAnchorPlan } from "@/sections/chat/api/chat-submit-anchor";
import {
  isAbortError,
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

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

type FirstThreadDraft = {
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  requestId: string;
  scope: NoThreadChatRunScope;
};

type FirstThreadAnchorOwner = {
  requestId: string;
  scope: ThreadChatRunScope;
};

type ChatRunStopDisposition =
  | {
      controller: AbortController;
      kind: "first-submit-stream";
      requestId: string;
      restoreText: string;
      scope: ThreadChatRunScope;
    }
  | {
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
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const currentFirstThreadRequestIdRef = useRef<string | null>(null);
  const firstThreadCreateControllerRef = useRef<AbortController | null>(null);
  const firstThreadAnchorOwnerRef = useRef<FirstThreadAnchorOwner | null>(null);
  const firstThreadRequestSequenceRef = useRef(0);
  const firstThreadSubmittedTextRef = useRef<string | null>(null);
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

  const messages = useMemo(() => {
    if (threadId) {
      return messagesQuery.data ?? EMPTY_MESSAGES;
    }
    if (
      firstThreadDraft &&
      sameChatRunScope(firstThreadDraft.scope, visibleScope)
    ) {
      return firstThreadDraft.messages;
    }
    return EMPTY_MESSAGES;
  }, [firstThreadDraft, messagesQuery.data, threadId, visibleScope]);

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const error =
    visibleRun?.error ??
    visibleFirstThreadDraft?.error ??
    (threadId ? (messagesQuery.error ?? null) : null);
  const isLoading =
    (visibleRun !== null && visibleRun.error === null) ||
    (visibleFirstThreadDraft?.isLoading ?? false);

  const clearFirstThreadAnchorOwner = useCallback((requestId: string) => {
    if (firstThreadAnchorOwnerRef.current?.requestId === requestId) {
      firstThreadAnchorOwnerRef.current = null;
    }
  }, []);

  const clearFirstSubmitRunOwnership = useCallback(
    (stoppedRun: ActiveThreadChatRun | null) => {
      const stopDisposition = activeRunStopDispositionRef.current;

      if (
        stoppedRun &&
        stopDisposition?.kind === "first-submit-stream" &&
        stopDisposition.controller === stoppedRun.controller &&
        sameChatRunScope(stopDisposition.scope, stoppedRun.scope)
      ) {
        clearFirstThreadAnchorOwner(stopDisposition.requestId);
        activeRunStopDispositionRef.current = null;
      }
    },
    [clearFirstThreadAnchorOwner],
  );

  const clearFirstThreadRequest = useCallback(
    (
      requestId: string,
      {
        clearDraft,
      }: {
        clearDraft: boolean;
      },
    ) => {
      if (currentFirstThreadRequestIdRef.current !== requestId) {
        return false;
      }
      currentFirstThreadRequestIdRef.current = null;
      firstThreadCreateControllerRef.current?.abort();
      firstThreadCreateControllerRef.current = null;
      firstThreadSubmittedTextRef.current = null;
      if (clearDraft) {
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
      return true;
    },
    [],
  );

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

  const canHandleFirstThreadAnchorResult = useCallback(
    (requestId: string, scope: ThreadChatRunScope) => () => {
      const firstThreadAnchorOwner = firstThreadAnchorOwnerRef.current;
      return (
        firstThreadAnchorOwner !== null &&
        firstThreadAnchorOwner.requestId === requestId &&
        sameChatRunScope(firstThreadAnchorOwner.scope, scope)
      );
    },
    [],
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

  const setFirstSubmitStreamStopDisposition = useCallback(
    (run: ActiveThreadChatRun, requestId: string, restoreText: string) => {
      activeRunStopDispositionRef.current = {
        controller: run.controller,
        kind: "first-submit-stream",
        requestId,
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
      clearFirstSubmitRunOwnership(stoppedRun);

      const currentDraft = firstThreadDraftRef.current;
      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      if (currentFirstThreadRequestIdRef.current === currentDraft.requestId) {
        clearFirstThreadRequest(currentDraft.requestId, {
          clearDraft: true,
        });
        return;
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
    };
  }, [
    abortCurrentRunUnlessScope,
    clearFirstSubmitRunOwnership,
    clearFirstThreadRequest,
    firstThreadDraftRef,
    visibleScope,
    visibleScopeRef,
  ]);

  const stop = useCallback(() => {
    const runToStop = visibleRun ?? activeRun;
    if (runToStop) {
      const stopDisposition = activeRunStopDispositionRef.current;
      const ownsStopDisposition =
        stopDisposition?.controller === runToStop.controller &&
        sameChatRunScope(stopDisposition.scope, runToStop.scope);

      if (
        ownsStopDisposition &&
        stopDisposition.kind === "first-submit-stream"
      ) {
        const stoppedRun = abortRun(runToStop);
        if (!stoppedRun) {
          return;
        }
        clearFirstSubmitRunOwnership(stoppedRun);
        clearFirstThreadRequest(stopDisposition.requestId, {
          clearDraft: true,
        });
        onRestoreSubmittedText?.(stopDisposition.restoreText);
        requestThreadNavigation(null);
        return;
      }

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
      clearFirstSubmitRunOwnership(stoppedRun);
      if (visibleRun) {
        return;
      }
    }

    const requestId = currentFirstThreadRequestIdRef.current;

    if (!requestId) {
      return;
    }

    const submittedText = firstThreadSubmittedTextRef.current;
    if (submittedText === null) {
      return;
    }

    clearFirstThreadRequest(requestId, { clearDraft: true });
    onRestoreSubmittedText?.(submittedText);
    requestThreadNavigation(null);
  }, [
    activeRun,
    abortRun,
    clearFirstSubmitRunOwnership,
    clearFirstThreadRequest,
    onRestoreSubmittedText,
    requestThreadNavigation,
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
        clearFirstSubmitRunOwnership(supersededRun);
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

      const runScope: NoThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: null,
      };

      const previousFirstThreadRequestId =
        currentFirstThreadRequestIdRef.current;
      if (previousFirstThreadRequestId !== null) {
        requestThreadNavigation(null);
      }
      firstThreadCreateControllerRef.current?.abort();
      const createController = new AbortController();
      const requestId = String(++firstThreadRequestSequenceRef.current);
      currentFirstThreadRequestIdRef.current = requestId;
      firstThreadCreateControllerRef.current = createController;
      firstThreadSubmittedTextRef.current = submitPlan.trimmedMessage;

      setFirstThreadDraft({
        error: null,
        isLoading: true,
        messages: submitPlan.pendingMessages,
        requestId,
        scope: runScope,
      });

      void (async () => {
        if (
          currentFirstThreadRequestIdRef.current !== requestId ||
          !sameChatRunScope(visibleScopeRef.current, runScope)
        ) {
          return;
        }

        try {
          const thread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            submitPlan.trimmedMessage,
            createController.signal,
          );
          if (
            currentFirstThreadRequestIdRef.current !== requestId ||
            createController.signal.aborted ||
            !sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            return;
          }

          if (firstThreadCreateControllerRef.current === createController) {
            firstThreadCreateControllerRef.current = null;
          }

          upsertProjectThread(queryClient, { apiUrl, projectId }, thread);
          setThreadMessages(
            queryClient,
            apiUrl,
            thread.id,
            submitPlan.pendingMessages,
          );

          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };

          const submittedText = firstThreadSubmittedTextRef.current;
          const { run: threadRun, supersededRun } = startRun(threadScope);
          clearFirstSubmitRunOwnership(supersededRun);
          firstThreadAnchorOwnerRef.current = {
            requestId,
            scope: threadScope,
          };

          requestThreadNavigation(thread.id);
          if (submittedText) {
            setFirstSubmitStreamStopDisposition(
              threadRun,
              requestId,
              submittedText,
            );
          }
          if (
            submitAnchor &&
            isRunCurrent(threadRun) &&
            !threadRun.controller.signal.aborted
          ) {
            createAnchorForSubmittedMessage({
              canHandleResult: canHandleFirstThreadAnchorResult(
                requestId,
                threadScope,
              ),
              scope: threadScope,
              submitAnchor,
            });
          }
          const streamError = await runStream({
            context,
            request: (nextContext, signal) =>
              streamChatRun(
                apiUrl,
                thread.id,
                submitPlan.trimmedMessage,
                nextContext,
                submitPlan.humanMessage.id,
                signal,
              ),
            run: threadRun,
          });
          if (
            currentFirstThreadRequestIdRef.current === requestId &&
            sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            setFirstThreadDraft((currentDraft) =>
              currentDraft?.requestId === requestId
                ? { ...currentDraft, error: streamError, isLoading: false }
                : currentDraft,
            );
          }
        } catch (error) {
          if (isAbortError(error)) {
            clearFirstThreadRequest(requestId, { clearDraft: true });
            return;
          }
          if (
            currentFirstThreadRequestIdRef.current !== requestId ||
            !sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          clearFirstThreadRequest(requestId, { clearDraft: false });
          setFirstThreadDraft((currentDraft) =>
            currentDraft?.requestId === requestId
              ? {
                  ...currentDraft,
                  error: nextError,
                  isLoading: false,
                }
              : currentDraft,
          );
        }
      })();
    },
    [
      apiUrl,
      canHandleFirstThreadAnchorResult,
      canHandleVisibleAnchorResult,
      clearFirstSubmitRunOwnership,
      clearFirstThreadRequest,
      createAnchorForSubmittedMessage,
      isRunCurrent,
      projectId,
      queryClient,
      requestThreadNavigation,
      runStream,
      setConcreteSubmitStopDisposition,
      setFirstSubmitStreamStopDisposition,
      startRun,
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
      clearFirstSubmitRunOwnership(supersededRun);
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
      clearFirstSubmitRunOwnership,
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
      clearFirstSubmitRunOwnership(supersededRun);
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
      clearFirstSubmitRunOwnership,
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
