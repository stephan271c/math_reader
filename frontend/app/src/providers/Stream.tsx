import React, {
  createContext,
  useCallback,
  useContext,
  ReactNode,
  useEffect,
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
  type ChatSseStream,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import {
  appendAssistantText,
  contentToString,
  ensureAssistantMessage,
  finalizeAssistantMessage,
  upsertStep,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
} from "@/lib/chat-stream-state";
import { useProject } from "./Project";
import { useThreads } from "./Thread";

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

export const StreamProvider: React.FC<{ children: ReactNode }> = ({
  children,
}) => {
  const [threadId, setThreadId] = useQueryState("threadId");
  const { apiUrl, projectId, selectedDocumentIds } = useProject();
  const { getThreads, setThreads } = useThreads();
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const abortController = useRef<AbortController | null>(null);
  const skipInitialFetchForThreadId = useRef<string | null>(null);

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
        if (!cancelled)
          setError(err instanceof Error ? err : new Error(String(err)));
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

  const processStreamResponse = useCallback(
    async (activeThreadId: string, source: ChatSseStream) => {
      let assistantId = "";
      const fallbackAssistantId = `assistant-${Date.now()}`;
      for await (const event of readChatSse(source)) {
        switch (event.event) {
          case "message_start":
            assistantId = event.data.id;
            setMessages((current) =>
              ensureAssistantMessage(current, assistantId),
            );
            break;
          case "step_start":
            setMessages((current) =>
              upsertStep(
                current,
                event.data.id,
                event.data.title,
                "in_progress",
              ),
            );
            break;
          case "step_end":
            setMessages((current) =>
              upsertStep(current, event.data.id, event.data.title, "completed"),
            );
            break;
          case "text_delta":
            if (!assistantId) assistantId = fallbackAssistantId;
            setMessages((current) =>
              appendAssistantText(current, assistantId, event.data.delta),
            );
            break;
          case "message_end":
            setMessages((current) =>
              finalizeAssistantMessage(
                current,
                assistantId || event.data.id,
                event.data.id,
                event.data.content,
              ),
            );
            break;
          case "error":
            throw new Error(event.data.message || "Chat stream failed");
          case "done":
            break;
        }
      }
      if (activeThreadId) {
        setThreads(await getThreads());
      }
    },
    [getThreads, setThreads],
  );

  const runStreamingRequest = useCallback(
    (
      start: (
        signal: AbortSignal,
      ) => Promise<{ source: ChatSseStream; threadId: string }>,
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
        .find((message) => message.type === "human");
      const context = options?.context;
      if (!humanMessage || !context || !projectId) return;

      const userText = contentToString(humanMessage.content);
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
            selectedDocumentIds,
          );
          activeThreadId = thread.id;
          skipInitialFetchForThreadId.current = thread.id;
          setThreadId(thread.id);
        }

        const source = await streamChatRun(
          apiUrl,
          activeThreadId,
          userText,
          context,
          humanMessage.id,
          signal,
        );
        return { source, threadId: activeThreadId };
      });
    },
    [
      apiUrl,
      projectId,
      runStreamingRequest,
      selectedDocumentIds,
      setThreadId,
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
          const source = await rerunChatMessage(
            apiUrl,
            threadId,
            assistantMessageId,
            context,
            signal,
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
          const source = await editChatMessage(
            apiUrl,
            threadId,
            humanMessageId,
            trimmedMessage,
            context,
            signal,
          );
          return { source, threadId };
        },
        { onError: () => setMessages(previousMessages) },
      );
    },
    [apiUrl, isLoading, messages, runStreamingRequest, threadId],
  );

  const value: StreamContextType = {
    messages,
    values: { messages },
    isLoading,
    error,
    interrupt: undefined,
    submit,
    rerun,
    edit,
    stop,
    getMessagesMetadata: () => undefined,
    setBranch: () => undefined,
  };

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
