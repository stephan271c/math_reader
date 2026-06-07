import React, {
  createContext,
  useCallback,
  useContext,
  ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";

import {
  createProjectChatThreadForApi,
  editChatMessage,
  listChatThreadMessagesForApi,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import { createDocumentChatAnchor as createDocumentChatAnchorForApi } from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import type { ChatThread, Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import {
  contentToString,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
  upsertStreamingAssistantMessage,
} from "@/lib/chat-stream-state";
import { useProject } from "./Project";
import { useThreads } from "./Thread";
import { usePdfViewer } from "./PdfViewer";

export type StateType = {
  messages: Message[];
};

type SubmitPayload =
  | { messages?: Message[] }
  | Record<string, unknown>
  | undefined;
type SubmitOptions = {
  context?: ChatRunContext;
  optimisticValues?: (prev: StateType) => StateType;
  [key: string]: unknown;
};
type RunStreamingOptions = {
  onError?: () => void;
};

interface StreamContextType {
  messages: Message[];
  values: StateType;
  isLoading: boolean;
  error: Error | null;
  interrupt: undefined;
  submit: (payload: SubmitPayload, options?: SubmitOptions) => void;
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

const StreamContext = createContext<StreamContextType | undefined>(undefined);

function upsertThreadAtTop(
  threads: ChatThread[],
  thread: ChatThread,
): ChatThread[] {
  return [thread, ...threads.filter((item) => item.id !== thread.id)];
}

const getMessagesMetadata = () => undefined;
const setBranch = () => undefined;

export const StreamProvider: React.FC<{ children: ReactNode }> = ({
  children,
}) => {
  const [threadId, setThreadId] = useQueryState("threadId");
  const { apiUrl, projectId } = useProject();
  const { getThreads, setThreads } = useThreads();
  const { refreshDocumentChatAnchors } = usePdfViewer();
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const abortController = useRef<AbortController | null>(null);
  const skipInitialFetchForThreadId = useRef<string | null>(null);
  const lastSentPdfContextByThread = useRef<
    Map<string, ChatPdfContextSnapshot>
  >(new Map());

  useEffect(() => {
    if (!threadId) {
      setMessages([]);
      return;
    }
    if (skipInitialFetchForThreadId.current === threadId) {
      skipInitialFetchForThreadId.current = null;
      return;
    }
    let cancelled = false;
    listChatThreadMessagesForApi(apiUrl, threadId)
      .then((items) => {
        if (!cancelled) setMessages(items);
      })
      .catch((err) => {
        if (!cancelled) {
          logApiError("Failed to load chat messages", err);
          setError(err instanceof Error ? err : new Error(String(err)));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [apiUrl, threadId]);

  const stop = useCallback(() => {
    abortController.current?.abort();
    abortController.current = null;
    setIsLoading(false);
  }, []);

  useEffect(() => {
    lastSentPdfContextByThread.current.clear();
  }, [projectId]);

  const processStreamResponse = useCallback(
    async (activeThreadId: string, source: ChatUiMessageStream) => {
      try {
        for await (const assistant of readChatSse(source)) {
          if (assistant.parts.length === 0) {
            continue;
          }
          setMessages((current) =>
            upsertStreamingAssistantMessage(current, assistant),
          );
        }
      } finally {
        if (activeThreadId) {
          void getThreads()
            .then(setThreads)
            .catch((error) => {
              logApiError("Failed to refresh threads", error);
            });
        }
      }
    },
    [getThreads, setThreads],
  );

  const runStreamingRequest = useCallback(
    (
      start: (
        signal: AbortSignal,
      ) => Promise<{ source: ChatUiMessageStream; threadId: string }>,
      options?: RunStreamingOptions,
    ) => {
      setError(null);
      setIsLoading(true);
      const controller = new AbortController();
      abortController.current = controller;

      void start(controller.signal)
        .then(({ source, threadId: activeThreadId }) =>
          processStreamResponse(activeThreadId, source),
        )
        .catch((err) => {
          if ((err as Error).name === "AbortError") return;
          const nextError = err instanceof Error ? err : new Error(String(err));
          logApiError("Chat request failed", err);
          options?.onError?.();
          setError(nextError);
          toast.error("Chat request failed", {
            description: nextError.message,
          });
        })
        .finally(() => {
          setIsLoading(false);
          abortController.current = null;
        });
    },
    [processStreamResponse],
  );

  const submit = useCallback(
    (payload: SubmitPayload, options?: SubmitOptions) => {
      const payloadMessages = Array.isArray(payload?.messages)
        ? payload.messages
        : [];
      const humanMessage = [...payloadMessages]
        .reverse()
        .find((message) => message.role === "user");
      const context = options?.context;
      if (!humanMessage || !context || !projectId) return;

      const userText = contentToString(humanMessage);
      if (!userText.trim()) return;

      setError(null);
      if (options?.optimisticValues) {
        setMessages(
          (current) =>
            options.optimisticValues?.({ messages: current }).messages ??
            current,
        );
      } else {
        setMessages((current) => [...current, humanMessage]);
      }

      runStreamingRequest(async (signal) => {
        let activeThreadId = threadId;
        if (!activeThreadId) {
          const thread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            userText,
          );
          activeThreadId = thread.id;
          setThreads((current) => upsertThreadAtTop(current, thread));
          skipInitialFetchForThreadId.current = thread.id;
          setThreadId(thread.id);
        }

        const pdfDelta = buildChatRunContextWithPdfDelta(
          context,
          lastSentPdfContextByThread.current.get(activeThreadId),
        );
        const source = await streamChatRun(
          apiUrl,
          activeThreadId,
          userText,
          pdfDelta.context,
          humanMessage.id,
          signal,
        );
        lastSentPdfContextByThread.current.set(
          activeThreadId,
          pdfDelta.nextSnapshot,
        );
        if (context.selection && humanMessage.id) {
          createDocumentChatAnchorForApi(
            apiUrl,
            context.selection.document_id,
            {
              thread_id: activeThreadId,
              message_id: humanMessage.id,
              selected_text: context.selection.text,
              pages: context.selection.pages,
              source_offsets: context.selection.source_offsets ?? null,
              sentence_indices: context.selection.sentence_indices ?? null,
            },
          )
            .then(() =>
              refreshDocumentChatAnchors(context.selection!.document_id),
            )
            .catch((error) => {
              logApiError("Failed to create chat anchor", error);
              const message =
                error instanceof Error
                  ? error.message
                  : "Unable to create chat anchor.";
              toast.warning("Chat anchor was not saved", {
                description: message,
              });
            });
        }
        return { source, threadId: activeThreadId };
      });
    },
    [
      apiUrl,
      projectId,
      refreshDocumentChatAnchors,
      runStreamingRequest,
      setThreadId,
      setThreads,
      threadId,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const previousMessages = messages;
      setMessages((current) =>
        removeMessageAndFollowing(current, assistantMessageId),
      );
      runStreamingRequest(
        async (signal) => {
          const pdfDelta = buildChatRunContextWithPdfDelta(
            context,
            lastSentPdfContextByThread.current.get(threadId),
          );
          const source = await rerunChatMessage(
            apiUrl,
            threadId,
            assistantMessageId,
            pdfDelta.context,
            signal,
          );
          lastSentPdfContextByThread.current.set(
            threadId,
            pdfDelta.nextSnapshot,
          );
          return { source, threadId };
        },
        { onError: () => setMessages(previousMessages) },
      );
    },
    [apiUrl, isLoading, messages, runStreamingRequest, threadId],
  );

  const edit = useCallback(
    (humanMessageId: string, message: string, context: ChatRunContext) => {
      if (!threadId || isLoading) return;
      const trimmedMessage = message.trim();
      if (!trimmedMessage) return;
      const previousMessages = messages;
      setMessages((current) =>
        replaceHumanMessageAndRemoveFollowing(
          current,
          humanMessageId,
          trimmedMessage,
        ),
      );
      runStreamingRequest(
        async (signal) => {
          const pdfDelta = buildChatRunContextWithPdfDelta(
            context,
            lastSentPdfContextByThread.current.get(threadId),
          );
          const source = await editChatMessage(
            apiUrl,
            threadId,
            humanMessageId,
            trimmedMessage,
            pdfDelta.context,
            signal,
          );
          lastSentPdfContextByThread.current.set(
            threadId,
            pdfDelta.nextSnapshot,
          );
          return { source, threadId };
        },
        { onError: () => setMessages(previousMessages) },
      );
    },
    [apiUrl, isLoading, messages, runStreamingRequest, threadId],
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
  const context = useContext(StreamContext);
  if (context === undefined) {
    throw new Error("useStreamContext must be used within a StreamProvider");
  }
  return context;
};

export default StreamContext;
