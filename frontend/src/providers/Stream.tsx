import React, {
  createContext,
  use,
  useCallback,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useQueryState } from "nuqs";

import { useThreadMessages } from "@/hooks/use-server-state";
import {
  editChatMessage,
  rerunChatMessage,
  streamChatRun,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/lib/chat-message-cache";
import {
  isAbortError,
  runChatStream,
  toError,
  type ChatStreamRequest,
} from "@/lib/chat-stream-runner";
import {
  appendOrReplaceHumanMessage,
  planEditMessages,
  planRerunMessages,
  prepareSubmittedHumanMessage,
} from "@/lib/chat-stream-state";
import {
  createAnchorForSubmit,
  createSubmitAnchorPlan,
  type SubmitAnchorPlan,
} from "@/lib/chat-submit-anchor";
import { createFirstChatThread } from "@/lib/chat-thread-bootstrap";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { useProject } from "./Project";
import {
  requireSubmitHumanMessage,
  type StateType,
  type SubmitOptions,
  type SubmitPayload,
} from "./stream-contracts";

export type {
  StateType,
  SubmitOptions,
  SubmitPayload,
} from "./stream-contracts";

interface StreamContextType {
  messages: Message[];
  values: StateType;
  isLoading: boolean;
  error: Error | null;
  interrupt: undefined;
  submit: (payload: SubmitPayload, options: SubmitOptions) => void;
  rerun: (assistantMessageId: string, context: ChatRunContext) => void;
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
  ) => void;
  stop: () => void;
  getMessagesMetadata: () => undefined;
  setBranch: () => void;
}

type ChatRuntimeState = {
  error: Error | null;
  isLoading: boolean;
};

type ActiveRunRef = {
  controller: AbortController;
  runId: string;
};

type PendingMessagesState = {
  apiUrl: string;
  messages: Message[];
  projectId: string;
};

const StreamContext = createContext<StreamContextType | undefined>(undefined);

const EMPTY_MESSAGES: Message[] = [];
const initialRuntimeState: ChatRuntimeState = {
  error: null,
  isLoading: false,
};
const getMessagesMetadata = () => undefined;
const setBranch = () => undefined;

export const StreamProvider: React.FC<{ children: ReactNode }> = ({
  children,
}) => {
  const [threadId, setThreadId] = useQueryState("threadId");
  const { apiUrl, projectId } = useProject();
  const queryClient = useQueryClient();
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const [runtime, setRuntime] = useState<ChatRuntimeState>(initialRuntimeState);
  const [pendingMessages, setPendingMessages] =
    useState<PendingMessagesState | null>(null);
  const activeRunRef = useRef<ActiveRunRef | null>(null);
  const currentScopeRef = useRef({ apiUrl, projectId });
  currentScopeRef.current = { apiUrl, projectId };
  const previousEffectScopeRef = useRef({ apiUrl, projectId });
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());
  const nextChatRunSequence = useRef(0);

  const messages = useMemo(() => {
    if (threadId) {
      return messagesQuery.data ?? EMPTY_MESSAGES;
    }
    if (
      pendingMessages &&
      pendingMessages.apiUrl === apiUrl &&
      pendingMessages.projectId === projectId
    ) {
      return pendingMessages.messages;
    }
    return EMPTY_MESSAGES;
  }, [apiUrl, messagesQuery.data, pendingMessages, projectId, threadId]);

  const error =
    runtime.error ?? (threadId ? (messagesQuery.error ?? null) : null);
  const isLoading = runtime.isLoading;

  const createChatRunId = useCallback(() => {
    nextChatRunSequence.current += 1;
    return `chat-run-${nextChatRunSequence.current}`;
  }, []);

  const isRunCurrent = useCallback((runId: string) => {
    return activeRunRef.current?.runId === runId;
  }, []);

  const abortActiveRun = useCallback(() => {
    const activeRun = activeRunRef.current;
    if (activeRun) {
      activeRun.controller.abort();
      activeRunRef.current = null;
    }
    setRuntime(initialRuntimeState);
  }, []);

  const startRun = useCallback(() => {
    const currentRun = activeRunRef.current;
    if (currentRun) {
      currentRun.controller.abort();
    }

    const runId = createChatRunId();
    const controller = new AbortController();
    activeRunRef.current = {
      controller,
      runId,
    };
    setRuntime({ error: null, isLoading: true });
    return { runId };
  }, [createChatRunId]);

  const finishRunAsIdle = useCallback(
    (runId: string) => {
      if (!isRunCurrent(runId)) {
        return;
      }
      activeRunRef.current = null;
      setRuntime(initialRuntimeState);
    },
    [isRunCurrent],
  );

  const failRun = useCallback(
    (runId: string, error: Error) => {
      if (!isRunCurrent(runId)) {
        return;
      }
      activeRunRef.current = null;
      setRuntime({ error, isLoading: false });
    },
    [isRunCurrent],
  );

  const isScopeCurrent = useCallback(
    (runApiUrl: string, runProjectId: string) =>
      currentScopeRef.current.apiUrl === runApiUrl &&
      currentScopeRef.current.projectId === runProjectId,
    [],
  );

  const runStream = useCallback(
    async (options: {
      context: ChatRunContext;
      request: ChatStreamRequest;
      rollbackMessages?: Message[];
      runApiUrl: string;
      runId: string;
      runProjectId: string;
      runThreadId: string;
      submitAnchor?: SubmitAnchorPlan | null;
    }) => {
      const {
        context,
        request,
        rollbackMessages,
        runApiUrl,
        runId,
        runProjectId,
        runThreadId,
        submitAnchor = null,
      } = options;
      const activeRun = activeRunRef.current;
      if (!activeRun || activeRun.runId !== runId) {
        return;
      }

      const result = await runChatStream({
        apiUrl: runApiUrl,
        context,
        isCurrentRun: () => isRunCurrent(runId),
        onStreamStarted: () =>
          createAnchorForSubmit({
            apiUrl: runApiUrl,
            isCurrentScope: () => isScopeCurrent(runApiUrl, runProjectId),
            queryClient,
            submitAnchor,
            threadId: runThreadId,
          }),
        pdfContextSnapshots: lastSentPdfContextByThread.current,
        projectId: runProjectId,
        queryClient,
        request,
        rollbackMessages,
        signal: activeRun.controller.signal,
        threadId: runThreadId,
      });

      if (result.status === "completed" || result.status === "aborted") {
        finishRunAsIdle(runId);
        return;
      }
      if (result.status === "failed") {
        failRun(runId, result.error);
      }
    },
    [failRun, finishRunAsIdle, isRunCurrent, isScopeCurrent, queryClient],
  );

  useEffect(() => {
    const previousScope = previousEffectScopeRef.current;
    if (
      previousScope.apiUrl !== apiUrl ||
      previousScope.projectId !== projectId
    ) {
      abortActiveRun();
      setPendingMessages(null);
      lastSentPdfContextByThread.current.clear();
    }
    previousEffectScopeRef.current = { apiUrl, projectId };
  }, [abortActiveRun, apiUrl, projectId]);

  const stop = useCallback(() => {
    abortActiveRun();
  }, [abortActiveRun]);

  const submit = useCallback(
    (payload: SubmitPayload, options: SubmitOptions) => {
      const humanMessage = requireSubmitHumanMessage(payload);
      const submitPlan = prepareSubmittedHumanMessage(humanMessage);
      if (!submitPlan) {
        return;
      }
      if (!projectId) {
        throw new Error("Cannot submit chat run: active project is required.");
      }

      const submitAnchor = createSubmitAnchorPlan(
        submitPlan.humanMessage,
        options.context,
      );

      if (threadId) {
        const { runId } = startRun();
        patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
          appendOrReplaceHumanMessage(currentMessages, submitPlan.humanMessage),
        );
        void runStream({
          context: options.context,
          request: (context, signal) =>
            streamChatRun(
              apiUrl,
              threadId,
              submitPlan.trimmedMessage,
              context,
              submitPlan.humanMessage.id,
              signal,
            ),
          runApiUrl: apiUrl,
          runId,
          runProjectId: projectId,
          runThreadId: threadId,
          submitAnchor,
        });
        return;
      }

      const { runId } = startRun();
      setPendingMessages({
        apiUrl,
        messages: submitPlan.pendingMessages,
        projectId,
      });

      void (async () => {
        const activeRun = activeRunRef.current;
        if (!activeRun || activeRun.runId !== runId) {
          return;
        }
        try {
          const thread = await createFirstChatThread({
            apiUrl,
            isCurrentScope: () =>
              isRunCurrent(runId) && isScopeCurrent(apiUrl, projectId),
            pendingMessages: submitPlan.pendingMessages,
            projectId,
            queryClient,
            signal: activeRun.controller.signal,
            title: submitPlan.trimmedMessage,
          });
          if (!thread) {
            return;
          }
          setPendingMessages(null);
          void setThreadId(thread.id);
          await runStream({
            context: options.context,
            request: (context, signal) =>
              streamChatRun(
                apiUrl,
                thread.id,
                submitPlan.trimmedMessage,
                context,
                submitPlan.humanMessage.id,
                signal,
              ),
            runApiUrl: apiUrl,
            runId,
            runProjectId: projectId,
            runThreadId: thread.id,
            submitAnchor,
          });
        } catch (error) {
          if (isAbortError(error)) {
            finishRunAsIdle(runId);
            return;
          }
          if (!isRunCurrent(runId) || !isScopeCurrent(apiUrl, projectId)) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          failRun(runId, nextError);
        }
      })();
    },
    [
      apiUrl,
      failRun,
      finishRunAsIdle,
      isRunCurrent,
      isScopeCurrent,
      projectId,
      queryClient,
      runStream,
      setThreadId,
      startRun,
      threadId,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;

      const rerunPlan = planRerunMessages(messages, assistantMessageId);
      const { runId } = startRun();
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
        runApiUrl: apiUrl,
        runId,
        runProjectId: projectId,
        runThreadId: threadId,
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
      const { runId } = startRun();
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
        runApiUrl: apiUrl,
        runId,
        runProjectId: projectId,
        runThreadId: threadId,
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

  const values = useMemo<StateType>(() => ({ messages }), [messages]);

  const value = useMemo<StreamContextType>(
    () => ({
      messages,
      values,
      isLoading,
      error,
      interrupt: undefined,
      submit,
      rerun,
      edit,
      stop,
      getMessagesMetadata,
      setBranch,
    }),
    [messages, values, isLoading, error, submit, rerun, edit, stop],
  );

  return (
    <StreamContext.Provider value={value}>{children}</StreamContext.Provider>
  );
};

export const useStreamContext = (): StreamContextType => {
  const context = use(StreamContext);
  if (context === undefined) {
    throw new Error("useStreamContext must be used within a StreamProvider");
  }
  return context;
};

export default StreamContext;
