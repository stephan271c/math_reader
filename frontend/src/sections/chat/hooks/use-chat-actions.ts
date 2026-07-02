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
  setThreadId: (
    threadId: string | null,
    options?: { beforeCommit?: () => void },
  ) => Promise<unknown>;
};

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

type FirstThreadDraft = {
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  requestId: string;
  scope: NoThreadChatRunScope;
};

type PendingFirstThreadRouteWrite = {
  requestId: string;
  selectingThreadId: string;
  restoreToThreadId: string | null;
};

type FirstThreadRouteCommit = {
  fromThreadId: string | null;
  routeWrite: PendingFirstThreadRouteWrite;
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
  const { createAnchorForSubmittedMessage } = useChatAnchorActions({
    visibleScope,
  });
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const currentFirstThreadRequestIdRef = useRef<string | null>(null);
  const firstThreadCreateControllerRef = useRef<AbortController | null>(null);
  const pendingFirstThreadRouteWriteRef =
    useRef<PendingFirstThreadRouteWrite | null>(null);
  const firstThreadRouteCommitRef = useRef<FirstThreadRouteCommit | null>(null);
  const firstThreadRequestSequenceRef = useRef(0);
  const firstThreadSubmittedTextRef = useRef<string | null>(null);
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const {
    abortRunForScope,
    failRun,
    finishRun,
    isRunCurrent,
    startRun,
    visibleRun,
  } = useActiveChatRun({ visibleScope });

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

  const clearFirstThreadRequest = useCallback(
    (requestId: string, { clearDraft }: { clearDraft: boolean }) => {
      if (currentFirstThreadRequestIdRef.current !== requestId) {
        return false;
      }
      currentFirstThreadRequestIdRef.current = null;
      firstThreadCreateControllerRef.current?.abort();
      firstThreadCreateControllerRef.current = null;
      if (pendingFirstThreadRouteWriteRef.current?.requestId === requestId) {
        pendingFirstThreadRouteWriteRef.current = null;
      }
      if (
        firstThreadRouteCommitRef.current?.routeWrite.requestId === requestId
      ) {
        firstThreadRouteCommitRef.current = null;
      }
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

  const runStream = useCallback(
    async (options: {
      context: ChatRunContext;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
      run: ActiveThreadChatRun;
    }) => {
      const { context, request, rollbackMessages, run } = options;
      if (!isRunCurrent(run)) {
        return;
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
      } catch (error) {
        if (!isRunCurrent(run)) {
          return;
        }
        const nextError = toError(error);
        logApiError("Chat request failed", error);
        failRun(run, nextError);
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

      const routeCommit = firstThreadRouteCommitRef.current;
      const isFirstThreadSetterLanding =
        routeCommit !== null &&
        cleanupScope.apiUrl === currentScope.apiUrl &&
        cleanupScope.projectId === currentScope.projectId &&
        cleanupScope.threadId === routeCommit.fromThreadId &&
        currentScope.threadId === routeCommit.routeWrite.selectingThreadId;
      if (isFirstThreadSetterLanding) {
        firstThreadRouteCommitRef.current = null;
        return;
      }
      if (routeCommit !== null) {
        firstThreadRouteCommitRef.current = null;
      }

      const pendingRouteWrite = pendingFirstThreadRouteWriteRef.current;
      if (
        pendingRouteWrite !== null &&
        cleanupScope.apiUrl === currentScope.apiUrl &&
        cleanupScope.projectId === currentScope.projectId &&
        cleanupScope.threadId === pendingRouteWrite.selectingThreadId &&
        currentScope.threadId !== pendingRouteWrite.selectingThreadId
      ) {
        clearFirstThreadRequest(pendingRouteWrite.requestId, {
          clearDraft: true,
        });
      }

      if (
        cleanupScope.apiUrl !== currentScope.apiUrl ||
        cleanupScope.projectId !== currentScope.projectId
      ) {
        pdfContextSnapshots.clear();
      }

      abortRunForScope(cleanupScope);

      const requestId = currentFirstThreadRequestIdRef.current;
      if (!requestId) {
        return;
      }

      const currentDraft = firstThreadDraftRef.current;
      const isLeavingDraftScope =
        currentDraft?.requestId === requestId &&
        sameChatRunScope(currentDraft.scope, cleanupScope);

      if (isLeavingDraftScope) {
        clearFirstThreadRequest(requestId, { clearDraft: true });
      }
    };
  }, [
    abortRunForScope,
    clearFirstThreadRequest,
    firstThreadDraftRef,
    visibleScope,
    visibleScopeRef,
  ]);

  const stop = useCallback(() => {
    const runToStop = visibleRun;
    const requestId = currentFirstThreadRequestIdRef.current;

    abortRunForScope(visibleScope);

    if (runToStop?.stopRestoreText !== undefined) {
      onRestoreSubmittedText?.(runToStop.stopRestoreText);
      if (sameChatRunScope(runToStop.scope, visibleScope)) {
        void setThreadId(null);
      }
      return;
    }

    if (!requestId) {
      return;
    }

    const submittedText = firstThreadSubmittedTextRef.current;
    if (submittedText === null) {
      return;
    }

    clearFirstThreadRequest(requestId, { clearDraft: true });
    onRestoreSubmittedText?.(submittedText);
    void setThreadId(null);
  }, [
    abortRunForScope,
    clearFirstThreadRequest,
    onRestoreSubmittedText,
    setThreadId,
    visibleRun,
    visibleScope,
  ]);

  const supersedePendingFirstThreadBeforeConcreteRun = useCallback(
    (runScope: ThreadChatRunScope) => {
      const pendingRequestId = currentFirstThreadRequestIdRef.current;
      if (!pendingRequestId) {
        return;
      }

      const pendingRouteWrite = pendingFirstThreadRouteWriteRef.current;
      if (
        pendingRouteWrite?.requestId === pendingRequestId &&
        pendingRouteWrite.selectingThreadId === runScope.threadId
      ) {
        pendingRouteWrite.restoreToThreadId = runScope.threadId;
      }
      clearFirstThreadRequest(pendingRequestId, { clearDraft: true });
    },
    [clearFirstThreadRequest],
  );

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
        supersedePendingFirstThreadBeforeConcreteRun(runScope);
        const run = startRun(runScope);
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
          const pendingRouteWrite: PendingFirstThreadRouteWrite = {
            requestId,
            restoreToThreadId: visibleScopeRef.current.threadId,
            selectingThreadId: thread.id,
          };
          let routeCommit: FirstThreadRouteCommit | null = null;

          const restoreCommittedRouteWrite = async () => {
            if (!routeCommit) {
              return;
            }
            const latestScope = visibleScopeRef.current;
            const restoreToThreadId = routeCommit.routeWrite.restoreToThreadId;
            if (
              latestScope.apiUrl !== threadScope.apiUrl ||
              latestScope.projectId !== threadScope.projectId ||
              latestScope.threadId !== threadScope.threadId ||
              restoreToThreadId === threadScope.threadId
            ) {
              return;
            }
            try {
              await setThreadId(restoreToThreadId);
            } catch {
              // A stale first-submit route repair should not surface an error.
            }
          };

          let routeSelectionError: unknown = null;
          pendingFirstThreadRouteWriteRef.current = pendingRouteWrite;
          try {
            await setThreadId(thread.id, {
              beforeCommit: () => {
                const fromThreadId = visibleScopeRef.current.threadId;
                pendingRouteWrite.restoreToThreadId = fromThreadId;
                routeCommit = {
                  fromThreadId,
                  routeWrite: pendingRouteWrite,
                };
                firstThreadRouteCommitRef.current = routeCommit;
              },
            });
          } catch (error) {
            routeSelectionError = error;
          }
          if (
            pendingFirstThreadRouteWriteRef.current === pendingRouteWrite
          ) {
            pendingFirstThreadRouteWriteRef.current = null;
          }

          if (routeSelectionError !== null) {
            if (currentFirstThreadRequestIdRef.current !== requestId) {
              await restoreCommittedRouteWrite();
              return;
            }

            clearFirstThreadRequest(requestId, { clearDraft: false });
            await restoreCommittedRouteWrite();
            if (sameChatRunScope(visibleScopeRef.current, runScope)) {
              const nextError = toError(routeSelectionError);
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
            return;
          }

          if (
            currentFirstThreadRequestIdRef.current !== requestId ||
            createController.signal.aborted
          ) {
            await restoreCommittedRouteWrite();
            return;
          }

          if (!sameChatRunScope(visibleScopeRef.current, threadScope)) {
            clearFirstThreadRequest(requestId, { clearDraft: true });
            await restoreCommittedRouteWrite();
            return;
          }

          const submittedText = firstThreadSubmittedTextRef.current;
          clearFirstThreadRequest(requestId, { clearDraft: false });
          const threadRun = startRun(threadScope, {
            ...(submittedText ? { stopRestoreText: submittedText } : {}),
          });
          setFirstThreadDraft((currentDraft) =>
            currentDraft?.requestId === requestId ? null : currentDraft,
          );
          if (
            submitAnchor &&
            isRunCurrent(threadRun) &&
            !threadRun.controller.signal.aborted
          ) {
            createAnchorForSubmittedMessage({
              scope: threadScope,
              submitAnchor,
            });
          }
          await runStream({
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
      clearFirstThreadRequest,
      createAnchorForSubmittedMessage,
      isRunCurrent,
      projectId,
      queryClient,
      runStream,
      setThreadId,
      startRun,
      supersedePendingFirstThreadBeforeConcreteRun,
      threadId,
      visibleScopeRef,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;

      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
      const rerunPlan = planRerunMessages(messages, assistantMessageId);
      supersedePendingFirstThreadBeforeConcreteRun(runScope);
      const run = startRun(runScope);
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
      runStream,
      startRun,
      supersedePendingFirstThreadBeforeConcreteRun,
      threadId,
    ],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const editPlan = planEditMessages(messages, humanMessageId, message);
      if (!editPlan) return;
      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
      supersedePendingFirstThreadBeforeConcreteRun(runScope);
      const run = startRun(runScope);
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
      runStream,
      startRun,
      supersedePendingFirstThreadBeforeConcreteRun,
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
