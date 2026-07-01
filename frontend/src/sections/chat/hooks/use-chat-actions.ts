"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  isAbortError,
  runChatStream,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/api/chat-stream-runner";
import { createFirstChatThread } from "@/sections/chat/api/chat-thread-bootstrap";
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
  projectId: string;
  threadId: string | null;
  setThreadId: (threadId: string | null) => Promise<unknown>;
};

type PendingMessagesState = {
  messages: Message[];
  scope: NoThreadChatRunScope;
};

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

type FirstThreadBootstrap = {
  controller: AbortController;
  error: Error | null;
  handoffThreadScope: ThreadChatRunScope | null;
  noThreadScope: NoThreadChatRunScope;
};

const EMPTY_MESSAGES: Message[] = [];

function isFirstThreadBootstrapInScope(
  bootstrap: FirstThreadBootstrap,
  scope: ChatRunScope,
): boolean {
  return (
    sameChatRunScope(bootstrap.noThreadScope, scope) ||
    (bootstrap.handoffThreadScope !== null &&
      sameChatRunScope(bootstrap.handoffThreadScope, scope))
  );
}

export function useChatActions({
  apiUrl,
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
  const [pendingMessages, setPendingMessages] =
    useState<PendingMessagesState | null>(null);
  const [firstThreadBootstrap, setFirstThreadBootstrap] =
    useState<FirstThreadBootstrap | null>(null);
  const firstThreadBootstrapRef = useRef<FirstThreadBootstrap | null>(null);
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

  const writeFirstThreadBootstrap = useCallback(
    (nextBootstrap: FirstThreadBootstrap | null) => {
      firstThreadBootstrapRef.current = nextBootstrap;
      setFirstThreadBootstrap(nextBootstrap);
    },
    [],
  );

  const isFirstThreadBootstrapCurrent = useCallback(
    (bootstrap: FirstThreadBootstrap) => {
      const currentBootstrap = firstThreadBootstrapRef.current;
      return currentBootstrap?.controller === bootstrap.controller;
    },
    [],
  );

  const isFirstThreadBootstrapVisible = useCallback(
    (bootstrap: FirstThreadBootstrap) => {
      const currentBootstrap = firstThreadBootstrapRef.current;
      return (
        currentBootstrap?.controller === bootstrap.controller &&
        isFirstThreadBootstrapInScope(
          currentBootstrap,
          visibleScopeRef.current,
        )
      );
    },
    [visibleScopeRef],
  );

  const abortFirstThreadBootstrapForScope = useCallback(
    (scope: ChatRunScope) => {
      const currentBootstrap = firstThreadBootstrapRef.current;
      if (
        !currentBootstrap ||
        !isFirstThreadBootstrapInScope(currentBootstrap, scope)
      ) {
        return;
      }
      currentBootstrap.controller.abort();
      writeFirstThreadBootstrap(null);
    },
    [writeFirstThreadBootstrap],
  );

  const abortStaleFirstThreadBootstrapForScope = useCallback(
    (scope: ChatRunScope, currentVisibleScope: ChatRunScope) => {
      const currentBootstrap = firstThreadBootstrapRef.current;
      if (!currentBootstrap) {
        return;
      }
      const isNoThreadToHandoffThreadCleanup =
        sameChatRunScope(currentBootstrap.noThreadScope, scope) &&
        currentBootstrap.handoffThreadScope !== null &&
        sameChatRunScope(
          currentBootstrap.handoffThreadScope,
          currentVisibleScope,
        );
      if (isNoThreadToHandoffThreadCleanup) {
        return;
      }
      if (!isFirstThreadBootstrapInScope(currentBootstrap, scope)) {
        return;
      }
      currentBootstrap.controller.abort();
      writeFirstThreadBootstrap(null);
    },
    [writeFirstThreadBootstrap],
  );

  const messages = useMemo(() => {
    if (threadId) {
      return messagesQuery.data ?? EMPTY_MESSAGES;
    }
    if (
      pendingMessages &&
      sameChatRunScope(pendingMessages.scope, visibleScope)
    ) {
      return pendingMessages.messages;
    }
    return EMPTY_MESSAGES;
  }, [messagesQuery.data, pendingMessages, threadId, visibleScope]);

  const visibleFirstThreadBootstrap = useMemo(
    () =>
      firstThreadBootstrap &&
      isFirstThreadBootstrapInScope(firstThreadBootstrap, visibleScope)
        ? firstThreadBootstrap
        : null,
    [firstThreadBootstrap, visibleScope],
  );

  const error =
    visibleRun?.error ??
    visibleFirstThreadBootstrap?.error ??
    (threadId ? (messagesQuery.error ?? null) : null);
  const isLoading =
    (visibleRun !== null && visibleRun.error === null) ||
    (visibleFirstThreadBootstrap !== null &&
      visibleFirstThreadBootstrap.error === null);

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
    return () => {
      const currentScope = visibleScopeRef.current;
      if (sameChatRunScope(cleanupScope, currentScope)) {
        return;
      }
      abortRunForScope(cleanupScope);
      abortStaleFirstThreadBootstrapForScope(cleanupScope, currentScope);
      setPendingMessages((currentMessages) =>
        currentMessages && sameChatRunScope(currentMessages.scope, cleanupScope)
          ? null
          : currentMessages,
      );
      if (
        cleanupScope.apiUrl !== currentScope.apiUrl ||
        cleanupScope.projectId !== currentScope.projectId
      ) {
        lastSentPdfContextByThread.current.clear();
      }
    };
  }, [
    abortStaleFirstThreadBootstrapForScope,
    abortRunForScope,
    visibleScope,
    visibleScopeRef,
  ]);

  const stop = useCallback(() => {
    abortRunForScope(visibleScope);
    abortFirstThreadBootstrapForScope(visibleScope);
  }, [abortFirstThreadBootstrapForScope, abortRunForScope, visibleScope]);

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
      const currentBootstrap = firstThreadBootstrapRef.current;
      if (currentBootstrap) {
        currentBootstrap.controller.abort();
      }
      const bootstrap: FirstThreadBootstrap = {
        controller: new AbortController(),
        error: null,
        handoffThreadScope: null,
        noThreadScope: runScope,
      };
      writeFirstThreadBootstrap(bootstrap);
      setPendingMessages({
        messages: submitPlan.pendingMessages,
        scope: runScope,
      });

      void (async () => {
        if (!isFirstThreadBootstrapVisible(bootstrap)) {
          return;
        }
        try {
          const thread = await createFirstChatThread({
            apiUrl,
            isCurrentScope: () => isFirstThreadBootstrapVisible(bootstrap),
            pendingMessages: submitPlan.pendingMessages,
            projectId,
            queryClient,
            signal: bootstrap.controller.signal,
            title: submitPlan.trimmedMessage,
          });
          if (!thread) {
            return;
          }
          if (!isFirstThreadBootstrapVisible(bootstrap)) {
            return;
          }
          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };
          const handoffBootstrap: FirstThreadBootstrap = {
            ...bootstrap,
            handoffThreadScope: threadScope,
          };
          writeFirstThreadBootstrap(handoffBootstrap);
          await setThreadId(thread.id);
          if (
            !isFirstThreadBootstrapCurrent(bootstrap) ||
            bootstrap.controller.signal.aborted ||
            !sameChatRunScope(visibleScopeRef.current, threadScope)
          ) {
            return;
          }
          const threadRun = startRun(threadScope);
          writeFirstThreadBootstrap(null);
          setPendingMessages(null);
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
            if (isFirstThreadBootstrapCurrent(bootstrap)) {
              writeFirstThreadBootstrap(null);
            }
            return;
          }
          if (!isFirstThreadBootstrapVisible(bootstrap)) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          const currentBootstrap = firstThreadBootstrapRef.current;
          if (currentBootstrap?.controller === bootstrap.controller) {
            writeFirstThreadBootstrap({
              ...currentBootstrap,
              error: nextError,
            });
          }
        }
      })();
    },
    [
      apiUrl,
      createAnchorForSubmittedMessage,
      isFirstThreadBootstrapCurrent,
      isFirstThreadBootstrapVisible,
      isRunCurrent,
      projectId,
      queryClient,
      runStream,
      setThreadId,
      startRun,
      threadId,
      visibleScopeRef,
      writeFirstThreadBootstrap,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;

      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
      const rerunPlan = planRerunMessages(messages, assistantMessageId);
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
      threadId,
    ],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const editPlan = planEditMessages(messages, humanMessageId, message);
      if (!editPlan) return;
      const runScope: ThreadChatRunScope = { apiUrl, projectId, threadId };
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
