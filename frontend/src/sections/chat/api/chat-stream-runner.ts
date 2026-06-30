import type { QueryClient } from "@tanstack/react-query";

import { readChatSse, type ChatUiMessageStream } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/cache/chat-message-cache";
import { applyStreamingAssistantSnapshot } from "@/sections/chat/transforms/chat-message-transforms";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";

export type ChatStreamRequest = (
  context: ChatRunContext,
  signal: AbortSignal,
) => Promise<ChatUiMessageStream>;

export function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    error.name === "AbortError"
  );
}

export function toError(error: unknown): Error {
  return error instanceof Error ? error : new Error(String(error));
}

export function pdfContextKey(apiUrl: string, threadId: string): string {
  return `${apiUrl}\u0000${threadId}`;
}

export function refreshChatThreadMetadata({
  apiUrl,
  projectId,
  queryClient,
}: {
  apiUrl: string;
  projectId: string;
  queryClient: QueryClient;
}): void {
  void invalidateProjectThreads(queryClient, { apiUrl, projectId }).catch(
    (error) => {
      logApiError("Failed to refresh threads", error);
    },
  );
}

export async function consumeChatStream({
  apiUrl,
  isCurrentRun,
  queryClient,
  source,
  threadId,
}: {
  apiUrl: string;
  isCurrentRun: () => boolean;
  queryClient: QueryClient;
  source: ChatUiMessageStream;
  threadId: string;
}): Promise<void> {
  for await (const assistant of readChatSse(source)) {
    if (!isCurrentRun()) {
      return;
    }
    patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
      applyStreamingAssistantSnapshot(currentMessages, assistant),
    );
  }
}

export async function runChatStream({
  apiUrl,
  context,
  isCurrentRun,
  pdfContextSnapshots,
  projectId,
  queryClient,
  request,
  rollbackMessages,
  signal,
  threadId,
}: {
  apiUrl: string;
  context: ChatRunContext;
  isCurrentRun: () => boolean;
  pdfContextSnapshots: Map<string, ChatPdfContextSnapshot>;
  projectId: string;
  queryClient: QueryClient;
  request: ChatStreamRequest;
  rollbackMessages?: Message[];
  signal: AbortSignal;
  threadId: string;
}): Promise<void> {
  try {
    const contextKey = pdfContextKey(apiUrl, threadId);
    const pdfDelta = buildChatRunContextWithPdfDelta(
      context,
      pdfContextSnapshots.get(contextKey),
    );
    const source = await request(pdfDelta.context, signal);
    if (!isCurrentRun() || signal.aborted) {
      return;
    }
    pdfContextSnapshots.set(contextKey, pdfDelta.nextSnapshot);

    await consumeChatStream({
      apiUrl,
      isCurrentRun,
      queryClient,
      source,
      threadId,
    });
    if (!isCurrentRun() || signal.aborted) {
      return;
    }

    refreshChatThreadMetadata({ apiUrl, projectId, queryClient });
  } catch (error) {
    if (isAbortError(error) || signal.aborted) {
      return;
    }
    if (!isCurrentRun()) {
      return;
    }
    if (rollbackMessages) {
      setThreadMessages(queryClient, apiUrl, threadId, rollbackMessages);
    }
    throw toError(error);
  }
}
