import type { QueryClient } from "@tanstack/react-query";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";

export type MessagePatch = (messages: Message[]) => Message[];

export function appendOrReplaceHumanMessage(
  messages: Message[],
  humanMessage: Message,
): Message[] {
  if (humanMessage.role !== "user") {
    throw new Error("Cannot append chat message: user message is required.");
  }

  const index = messages.findIndex((message) => message.id === humanMessage.id);
  if (index < 0) {
    return [...messages, humanMessage];
  }

  return messages.map((message, itemIndex) =>
    itemIndex === index ? humanMessage : message,
  );
}

export function patchThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
  patch: MessagePatch,
): void {
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages(apiUrl, threadId),
    (messages) => patch(messages ?? []),
  );
}

export function setThreadMessages(
  queryClient: QueryClient,
  apiUrl: string,
  threadId: string,
  messages: Message[],
): void {
  patchThreadMessages(queryClient, apiUrl, threadId, () => messages);
}
