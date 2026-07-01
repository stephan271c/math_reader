"use client";

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryClient } from "@tanstack/react-query";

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
import {
  createAnchorForSubmit,
  createSubmitAnchorPlan,
  type SubmitAnchorPlan,
} from "@/sections/chat/api/chat-submit-anchor";
import {
  isAbortError,
  runChatStream,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/api/chat-stream-runner";
import { createFirstChatThread } from "@/sections/chat/api/chat-thread-bootstrap";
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

type ChatRunScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

type ThreadChatRunScope = ChatRunScope & { threadId: string };

type ActiveChatRun = {
  scope: ChatRunScope;
  controller: AbortController;
  error: Error | null;
};

type ActiveThreadChatRun = ActiveChatRun & {
  scope: ThreadChatRunScope;
};

type PendingMessagesState = {
  messages: Message[];
  scope: ChatRunScope;
};

const EMPTY_MESSAGES: Message[] = [];

function sameChatRunScope(left: ChatRunScope, right: ChatRunScope): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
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
  const queryClient = useQueryClient();
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const [activeRun, setActiveRun] = useState<ActiveChatRun | null>(null);
  const [pendingMessages, setPendingMessages] =
    useState<PendingMessagesState | null>(null);
  const activeRunRef = useRef<ActiveChatRun | null>(null);
  const currentScopeRef = useRef<ChatRunScope>(visibleScope);
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const visibleRun = activeRun
    ? sameChatRunScope(activeRun.scope, visibleScope)
      ? activeRun
      : null
    : null;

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

  const error =
    visibleRun?.error ?? (threadId ? (messagesQuery.error ?? null) : null);
  const isLoading = visibleRun !== null && visibleRun.error === null;

  useLayoutEffect(() => {
    currentScopeRef.current = visibleScope;
  }, [visibleScope]);

  const writeActiveRun = useCallback((nextRun: ActiveChatRun | null) => {
    activeRunRef.current = nextRun;
    setActiveRun(nextRun);
  }, []);

  const isRunCurrent = useCallback((run: ActiveChatRun) => {
    const currentRun = activeRunRef.current;
    if (!currentRun) {
      return false;
    }
    return (
      currentRun.controller === run.controller &&
      sameChatRunScope(currentRun.scope, run.scope)
    );
  }, []);

  const abortRunForScope = useCallback(
    (scope: ChatRunScope) => {
      const currentRun = activeRunRef.current;
      if (!currentRun || !sameChatRunScope(currentRun.scope, scope)) {
        return;
      }
      currentRun.controller.abort();
      writeActiveRun(null);
    },
    [writeActiveRun],
  );

  const startRun = useCallback(
    <Scope extends ChatRunScope>(scope: Scope): ActiveChatRun & {
      scope: Scope;
    } => {
      const currentRun = activeRunRef.current;
      if (currentRun) {
        currentRun.controller.abort();
      }

      const controller = new AbortController();
      const run: ActiveChatRun & { scope: Scope } = {
        controller,
        error: null,
        scope,
      };
      writeActiveRun(run);
      return run;
    },
    [writeActiveRun],
  );

  const finishRun = useCallback(
    (run: ActiveChatRun) => {
      if (!isRunCurrent(run)) {
        return;
      }
      writeActiveRun(null);
    },
    [isRunCurrent, writeActiveRun],
  );

  const failRun = useCallback(
    (run: ActiveChatRun, error: Error) => {
      if (!isRunCurrent(run)) {
        return;
      }
      writeActiveRun({ ...run, error });
    },
    [isRunCurrent, writeActiveRun],
  );

  const isScopeCurrent = useCallback((scope: ChatRunScope) => {
    return sameChatRunScope(currentScopeRef.current, scope);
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

  const createSubmitStreamRequest = useCallback(
    ({
      request,
      run,
      submitAnchor,
    }: {
      request: ChatStreamRequest;
      run: ActiveThreadChatRun;
      submitAnchor: SubmitAnchorPlan | null;
    }): ChatStreamRequest =>
      async (context, signal) => {
        const source = await request(context, signal);
        if (
          isRunCurrent(run) &&
          isScopeCurrent(run.scope) &&
          !signal.aborted
        ) {
          createAnchorForSubmit({
            apiUrl: run.scope.apiUrl,
            isCurrentScope: () =>
              isScopeCurrent(run.scope) && !signal.aborted,
            queryClient,
            submitAnchor,
            threadId: run.scope.threadId,
          });
        }
        return source;
      },
    [isRunCurrent, isScopeCurrent, queryClient],
  );

  useEffect(() => {
    const cleanupScope = visibleScope;
    return () => {
      const currentScope = currentScopeRef.current;
      if (sameChatRunScope(cleanupScope, currentScope)) {
        return;
      }
      abortRunForScope(cleanupScope);
      setPendingMessages((currentMessages) =>
        currentMessages &&
        sameChatRunScope(currentMessages.scope, cleanupScope)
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
  }, [abortRunForScope, visibleScope]);

  const stop = useCallback(() => {
    abortRunForScope(visibleScope);
  }, [abortRunForScope, visibleScope]);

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
        void runStream({
          context,
          request: createSubmitStreamRequest({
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
            submitAnchor,
          }),
          run,
        });
        return;
      }

      const runScope: ChatRunScope = { apiUrl, projectId, threadId: null };
      const run = startRun(runScope);
      setPendingMessages({
        messages: submitPlan.pendingMessages,
        scope: runScope,
      });

      void (async () => {
        if (!isRunCurrent(run)) {
          return;
        }
        try {
          const thread = await createFirstChatThread({
            apiUrl,
            isCurrentScope: () =>
              isRunCurrent(run) && isScopeCurrent(runScope),
            pendingMessages: submitPlan.pendingMessages,
            projectId,
            queryClient,
            signal: run.controller.signal,
            title: submitPlan.trimmedMessage,
          });
          if (!thread) {
            return;
          }
          if (!isRunCurrent(run) || !isScopeCurrent(runScope)) {
            return;
          }
          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };
          const threadRun: ActiveThreadChatRun = {
            ...run,
            error: null,
            scope: threadScope,
          };
          writeActiveRun(threadRun);
          setPendingMessages(null);
          await setThreadId(thread.id);
          await runStream({
            context,
            request: createSubmitStreamRequest({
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
              submitAnchor,
            }),
            run: threadRun,
          });
        } catch (error) {
          if (isAbortError(error)) {
            finishRun(run);
            return;
          }
          if (!isRunCurrent(run) || !isScopeCurrent(runScope)) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          failRun(run, nextError);
        }
      })();
    },
    [
      apiUrl,
      createSubmitStreamRequest,
      failRun,
      finishRun,
      isRunCurrent,
      isScopeCurrent,
      projectId,
      queryClient,
      runStream,
      setThreadId,
      startRun,
      threadId,
      writeActiveRun,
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
