import type { QueryClient } from "@tanstack/react-query";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
export { appendOrReplaceHumanMessage } from "./chat-stream-state";

export type MessagePatch = (messages: Message[]) => Message[];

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
