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
  createChatThread,
  fetchChatMessages,
  readChatSse,
  streamChatRun,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import {
  appendAssistantText,
  contentToString,
  ensureAssistantMessage,
  finalizeAssistantMessage,
  upsertStep,
} from "@/lib/chat-stream-state";
import { useProject } from "./Project";
import { useThreads } from "./Thread";

export type StateType = {
  messages: Message[];
};

type SubmitPayload = { messages?: Message[] } | Record<string, unknown> | undefined;
type SubmitOptions = {
  context?: ChatRunContext;
  optimisticValues?: (prev: StateType) => StateType;
  [key: string]: unknown;
};

interface StreamContextType {
  messages: Message[];
  values: StateType;
  isLoading: boolean;
  error: Error | null;
  interrupt: undefined;
  submit: (payload: SubmitPayload, options?: SubmitOptions) => void;
  stop: () => void;
  getMessagesMetadata: () => undefined;
  setBranch: () => void;
}

const StreamContext = createContext<StreamContextType | undefined>(undefined);

export const StreamProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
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
    fetchChatMessages(apiUrl, threadId)
      .then((items) => {
        if (!cancelled) setMessages(items);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err : new Error(String(err)));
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

  const submit = useCallback(
    (payload: SubmitPayload, options?: SubmitOptions) => {
      const payloadMessages = Array.isArray(payload?.messages) ? payload.messages : [];
      const humanMessage = [...payloadMessages].reverse().find((message) => message.type === "human");
      const context = options?.context;
      if (!humanMessage || !context || !projectId) return;

      const userText = contentToString(humanMessage.content);
      if (!userText.trim()) return;

      setError(null);
      setIsLoading(true);
      if (options?.optimisticValues) {
        setMessages((current) => options.optimisticValues?.({ messages: current }).messages ?? current);
      } else {
        setMessages((current) => [...current, humanMessage]);
      }

      const controller = new AbortController();
      abortController.current = controller;

      void (async () => {
        let activeThreadId = threadId;
        if (!activeThreadId) {
          const thread = await createChatThread(apiUrl, projectId, selectedDocumentIds);
          activeThreadId = thread.id;
          skipInitialFetchForThreadId.current = thread.id;
          setThreadId(thread.id);
        }

        const response = await streamChatRun(
          apiUrl,
          activeThreadId,
          userText,
          context,
          controller.signal,
        );

        let assistantId = "";
        const fallbackAssistantId = `assistant-${Date.now()}`;
        for await (const event of readChatSse(response)) {
          switch (event.event) {
            case "message_start":
              assistantId = event.data.id;
              setMessages((current) => ensureAssistantMessage(current, assistantId));
              break;
            case "step_start":
              setMessages((current) =>
                upsertStep(current, event.data.id, event.data.title, "in_progress"),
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
        setThreads(await getThreads());
      })()
        .catch((err) => {
          if ((err as Error).name === "AbortError") return;
          const nextError = err instanceof Error ? err : new Error(String(err));
          setError(nextError);
          toast.error("Chat request failed", { description: nextError.message });
        })
        .finally(() => {
          setIsLoading(false);
          abortController.current = null;
        });
    },
    [apiUrl, getThreads, projectId, selectedDocumentIds, setThreadId, setThreads, threadId],
  );

  const value: StreamContextType = {
    messages,
    values: { messages },
    isLoading,
    error,
    interrupt: undefined,
    submit,
    stop,
    getMessagesMetadata: () => undefined,
    setBranch: () => undefined,
  };

  return <StreamContext.Provider value={value}>{children}</StreamContext.Provider>;
};

export const useStreamContext = (): StreamContextType => {
  const context = useContext(StreamContext);
  if (context === undefined) {
    throw new Error("useStreamContext must be used within a StreamProvider");
  }
  return context;
};

export default StreamContext;
