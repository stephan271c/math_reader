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
import { toast } from "sonner";

import { useThreadMessages } from "@/hooks/use-server-state";
import {
  createDocumentChatAnchor,
  type DocumentChatAnchorCreate,
  type DocumentChatAnchorRead,
} from "@/lib/backend-api";
import {
  createProjectChatThreadForApi,
  editChatMessage,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import {
  appendOrReplaceHumanMessage,
  patchThreadMessages,
  setThreadMessages,
} from "@/lib/chat-message-cache";
import {
  contentToString,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
  upsertStreamingAssistantMessage,
} from "@/lib/chat-stream-state";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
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

type ChatRuntimeStatus = "idle" | "creatingThread" | "streaming" | "error";

type ChatRuntimeState = {
  activeRunId: string | null;
  error: Error | null;
  status: ChatRuntimeStatus;
};

type ActiveRunRef = {
  apiUrl: string;
  controller: AbortController;
  projectId: string;
  runId: string;
  threadId: string | null;
};

type PendingMessagesState = {
  apiUrl: string;
  messages: Message[];
  projectId: string;
};

type SubmitAnchorPlan = {
  documentId: string;
  payload: Omit<DocumentChatAnchorCreate, "thread_id">;
};

const StreamContext = createContext<StreamContextType | undefined>(undefined);

const EMPTY_MESSAGES: Message[] = [];
const initialRuntimeState: ChatRuntimeState = {
  activeRunId: null,
  error: null,
  status: "idle",
};
const getMessagesMetadata = () => undefined;
const setBranch = () => undefined;

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    error.name === "AbortError"
  );
}

function toError(error: unknown): Error {
  return error instanceof Error ? error : new Error(String(error));
}

function pdfContextKey(apiUrl: string, threadId: string): string {
  return `${apiUrl}\u0000${threadId}`;
}

function createSubmitAnchorPlan(
  humanMessage: Message,
  context: ChatRunContext,
): SubmitAnchorPlan | null {
  const selection = context.selection;
  if (!selection || !humanMessage.id) {
    return null;
  }

  return {
    documentId: selection.document_id,
    payload: {
      message_id: humanMessage.id,
      pages: selection.pages,
      selected_text: selection.text,
      sentence_indices: selection.sentence_indices ?? null,
      source_offsets: selection.source_offsets ?? null,
    },
  };
}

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
  const isLoading =
    runtime.status === "creatingThread" || runtime.status === "streaming";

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

  const startRun = useCallback(
    (
      targetThreadId: string | null,
      status: Exclude<ChatRuntimeStatus, "idle" | "error">,
    ) => {
      const currentRun = activeRunRef.current;
      if (currentRun) {
        currentRun.controller.abort();
      }

      const runId = createChatRunId();
      const controller = new AbortController();
      activeRunRef.current = {
        apiUrl,
        controller,
        projectId,
        runId,
        threadId: targetThreadId,
      };
      setRuntime({ activeRunId: runId, error: null, status });
      return { runId };
    },
    [apiUrl, createChatRunId, projectId],
  );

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
      setRuntime({ activeRunId: null, error, status: "error" });
      toast.error("Chat request failed", {
        description: error.message,
      });
    },
    [isRunCurrent],
  );

  const refreshThreadMetadata = useCallback(
    (runApiUrl: string, runProjectId: string) => {
      void invalidateProjectThreads(queryClient, {
        apiUrl: runApiUrl,
        projectId: runProjectId,
      }).catch((error) => {
        logApiError("Failed to refresh threads", error);
      });
    },
    [queryClient],
  );

  const createAnchorForSubmit = useCallback(
    (
      runApiUrl: string,
      runProjectId: string,
      threadIdForAnchor: string,
      submitAnchor: SubmitAnchorPlan | null,
    ) => {
      if (!submitAnchor) {
        return;
      }

      const isCurrentScope = () =>
        currentScopeRef.current.apiUrl === runApiUrl &&
        currentScopeRef.current.projectId === runProjectId;
      const anchorPayload: DocumentChatAnchorCreate = {
        thread_id: threadIdForAnchor,
        ...submitAnchor.payload,
      };

      createDocumentChatAnchor(
        runApiUrl,
        submitAnchor.documentId,
        anchorPayload,
      )
        .then((anchor) => {
          if (
            !isCurrentScope() ||
            anchor.document_id !== submitAnchor.documentId ||
            anchor.thread_id !== threadIdForAnchor
          ) {
            return;
          }
          queryClient.setQueryData<DocumentChatAnchorRead[]>(
            queryKeys.documentChatAnchors(runApiUrl, submitAnchor.documentId),
            (anchors = []) => [
              anchor,
              ...anchors.filter((item) => item.id !== anchor.id),
            ],
          );
        })
        .catch((error) => {
          if (!isCurrentScope()) {
            return;
          }
          logApiError("Failed to create chat anchor", error);
          const message =
            error instanceof Error
              ? error.message
              : "Unable to create chat anchor.";
          toast.warning("Chat anchor was not saved", {
            description: message,
          });
        });
    },
    [queryClient],
  );

  const consumeStream = useCallback(
    async (
      runId: string,
      runApiUrl: string,
      runThreadId: string,
      source: ChatUiMessageStream,
    ) => {
      for await (const assistant of readChatSse(source)) {
        if (!isRunCurrent(runId)) {
          return;
        }
        if (assistant.parts.length === 0) {
          continue;
        }
        patchThreadMessages(
          queryClient,
          runApiUrl,
          runThreadId,
          (currentMessages) =>
            upsertStreamingAssistantMessage(currentMessages, assistant),
        );
      }
    },
    [isRunCurrent, queryClient],
  );

  const runStream = useCallback(
    async (options: {
      context: ChatRunContext;
      request: (
        context: ChatRunContext,
        signal: AbortSignal,
      ) => Promise<ChatUiMessageStream>;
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

      try {
        const pdfContextCacheKey = pdfContextKey(runApiUrl, runThreadId);
        const pdfDelta = buildChatRunContextWithPdfDelta(
          context,
          lastSentPdfContextByThread.current.get(pdfContextCacheKey),
        );
        const source = await request(
          pdfDelta.context,
          activeRun.controller.signal,
        );
        if (!isRunCurrent(runId)) {
          return;
        }
        lastSentPdfContextByThread.current.set(
          pdfContextCacheKey,
          pdfDelta.nextSnapshot,
        );
        createAnchorForSubmit(
          runApiUrl,
          runProjectId,
          runThreadId,
          submitAnchor,
        );
        await consumeStream(runId, runApiUrl, runThreadId, source);
        if (!isRunCurrent(runId)) {
          return;
        }
        refreshThreadMetadata(runApiUrl, runProjectId);
        finishRunAsIdle(runId);
      } catch (error) {
        if (isAbortError(error)) {
          finishRunAsIdle(runId);
          return;
        }
        if (!isRunCurrent(runId)) {
          return;
        }
        const nextError = toError(error);
        logApiError("Chat request failed", error);
        if (rollbackMessages) {
          setThreadMessages(
            queryClient,
            runApiUrl,
            runThreadId,
            rollbackMessages,
          );
        }
        failRun(runId, nextError);
      }
    },
    [
      consumeStream,
      createAnchorForSubmit,
      failRun,
      finishRunAsIdle,
      isRunCurrent,
      queryClient,
      refreshThreadMetadata,
    ],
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
      const trimmedMessage = contentToString(humanMessage).trim();
      if (!trimmedMessage) {
        return;
      }
      if (!projectId) {
        throw new Error("Cannot submit chat run: active project is required.");
      }

      const submitAnchor = createSubmitAnchorPlan(
        humanMessage,
        options.context,
      );

      if (threadId) {
        const { runId } = startRun(threadId, "streaming");
        patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
          appendOrReplaceHumanMessage(currentMessages, humanMessage),
        );
        void runStream({
          context: options.context,
          request: (context, signal) =>
            streamChatRun(
              apiUrl,
              threadId,
              trimmedMessage,
              context,
              humanMessage.id,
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

      const pending = [humanMessage];
      const { runId } = startRun(null, "creatingThread");
      setPendingMessages({ apiUrl, messages: pending, projectId });

      void (async () => {
        const activeRun = activeRunRef.current;
        if (!activeRun || activeRun.runId !== runId) {
          return;
        }
        try {
          const thread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            trimmedMessage,
            activeRun.controller.signal,
          );
          if (
            !isRunCurrent(runId) ||
            currentScopeRef.current.apiUrl !== apiUrl ||
            currentScopeRef.current.projectId !== projectId
          ) {
            return;
          }
          upsertProjectThread(queryClient, { apiUrl, projectId }, thread);
          setThreadMessages(queryClient, apiUrl, thread.id, pending);
          activeRun.threadId = thread.id;
          setPendingMessages(null);
          setRuntime({ activeRunId: runId, error: null, status: "streaming" });
          void setThreadId(thread.id);
          await runStream({
            context: options.context,
            request: (context, signal) =>
              streamChatRun(
                apiUrl,
                thread.id,
                trimmedMessage,
                context,
                humanMessage.id,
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
          if (
            !isRunCurrent(runId) ||
            currentScopeRef.current.apiUrl !== apiUrl ||
            currentScopeRef.current.projectId !== projectId
          ) {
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

      const previousMessages = messages;
      const nextMessages = removeMessageAndFollowing(
        previousMessages,
        assistantMessageId,
      );
      const { runId } = startRun(threadId, "streaming");
      setThreadMessages(queryClient, apiUrl, threadId, nextMessages);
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
        rollbackMessages: previousMessages,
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
      const trimmedMessage = message.trim();
      if (!trimmedMessage) return;

      const previousMessages = messages;
      const nextMessages = replaceHumanMessageAndRemoveFollowing(
        previousMessages,
        humanMessageId,
        trimmedMessage,
      );
      const { runId } = startRun(threadId, "streaming");
      setThreadMessages(queryClient, apiUrl, threadId, nextMessages);
      void runStream({
        context,
        request: (nextContext, signal) =>
          editChatMessage(
            apiUrl,
            threadId,
            humanMessageId,
            trimmedMessage,
            nextContext,
            signal,
          ),
        rollbackMessages: previousMessages,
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
