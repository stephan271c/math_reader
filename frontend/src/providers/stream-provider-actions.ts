import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import type { ChatUiMessageStream } from "@/lib/chat-api";
import type { Message } from "@/lib/chat-types";

type RunStreamingRequest = (
  start: (
    signal: AbortSignal,
  ) => Promise<{ source: ChatUiMessageStream; threadId: string }>,
  options?: { onError?: () => void },
) => void;

export function startValidatedChatMutation(options: {
  context: ChatRunContext;
  getNextMessages: (messages: Message[]) => Message[];
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  messages: Message[];
  request: (
    context: ChatRunContext,
    signal: AbortSignal,
  ) => Promise<ChatUiMessageStream>;
  runStreamingRequest: RunStreamingRequest;
  setMessages: (messages: Message[]) => void;
  threadId: string;
}): void {
  const previousMessages = options.messages;
  const nextMessages = options.getNextMessages(previousMessages);

  options.setMessages(nextMessages);
  options.runStreamingRequest(
    async (signal) => {
      const pdfDelta = buildChatRunContextWithPdfDelta(
        options.context,
        options.lastSentPdfContextByThread.get(options.threadId),
      );
      const source = await options.request(pdfDelta.context, signal);
      options.lastSentPdfContextByThread.set(
        options.threadId,
        pdfDelta.nextSnapshot,
      );
      return { source, threadId: options.threadId };
    },
    { onError: () => options.setMessages(previousMessages) },
  );
}
