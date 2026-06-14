import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import type { ChatUiMessageStream } from "@/lib/chat-api";
import type { Message } from "@/lib/chat-types";
import {
  startValidatedChatEdit,
  startValidatedChatRerun,
} from "./stream-contracts";

type RunStreamingRequest = (
  start: (
    signal: AbortSignal,
  ) => Promise<{ source: ChatUiMessageStream; threadId: string }>,
  options?: { onError?: () => void },
) => void;

type RerunChatMessageRequest = (
  apiUrl: string,
  threadId: string,
  assistantMessageId: string,
  context: ChatRunContext,
  signal?: AbortSignal,
) => Promise<ChatUiMessageStream>;

type EditChatMessageRequest = (
  apiUrl: string,
  threadId: string,
  humanMessageId: string,
  content: string,
  context: ChatRunContext,
  signal?: AbortSignal,
) => Promise<ChatUiMessageStream>;

export function startStreamProviderChatRerun(options: {
  apiUrl: string;
  assistantMessageId: string;
  context: ChatRunContext;
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  messages: Message[];
  rerunChatMessageRequest: RerunChatMessageRequest;
  runStreamingRequest: RunStreamingRequest;
  setMessages: (messages: Message[]) => void;
  threadId: string;
}): void {
  startValidatedChatRerun({
    assistantMessageId: options.assistantMessageId,
    messages: options.messages,
    setMessages: options.setMessages,
    startRequest: () => {
      options.runStreamingRequest(
        async (signal) => {
          const pdfDelta = buildChatRunContextWithPdfDelta(
            options.context,
            options.lastSentPdfContextByThread.get(options.threadId),
          );
          const source = await options.rerunChatMessageRequest(
            options.apiUrl,
            options.threadId,
            options.assistantMessageId,
            pdfDelta.context,
            signal,
          );
          options.lastSentPdfContextByThread.set(
            options.threadId,
            pdfDelta.nextSnapshot,
          );
          return { source, threadId: options.threadId };
        },
        { onError: () => options.setMessages(options.messages) },
      );
    },
  });
}

export function startStreamProviderChatEdit(options: {
  apiUrl: string;
  content: string;
  context: ChatRunContext;
  editChatMessageRequest: EditChatMessageRequest;
  humanMessageId: string;
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  messages: Message[];
  runStreamingRequest: RunStreamingRequest;
  setMessages: (messages: Message[]) => void;
  threadId: string;
}): void {
  startValidatedChatEdit({
    content: options.content,
    humanMessageId: options.humanMessageId,
    messages: options.messages,
    setMessages: options.setMessages,
    startRequest: () => {
      options.runStreamingRequest(
        async (signal) => {
          const pdfDelta = buildChatRunContextWithPdfDelta(
            options.context,
            options.lastSentPdfContextByThread.get(options.threadId),
          );
          const source = await options.editChatMessageRequest(
            options.apiUrl,
            options.threadId,
            options.humanMessageId,
            options.content,
            pdfDelta.context,
            signal,
          );
          options.lastSentPdfContextByThread.set(
            options.threadId,
            pdfDelta.nextSnapshot,
          );
          return { source, threadId: options.threadId };
        },
        { onError: () => options.setMessages(options.messages) },
      );
    },
  });
}
