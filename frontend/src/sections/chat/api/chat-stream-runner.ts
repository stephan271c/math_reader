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

export type ChatStreamRunResult =
  | { status: "aborted" | "completed" | "stale" }
  | { error: Error; status: "failed" };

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
}): Promise<"completed" | "stale"> {
  for await (const assistant of readChatSse(source)) {
    if (!isCurrentRun()) {
      return "stale";
    }
    patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
      applyStreamingAssistantSnapshot(currentMessages, assistant),
    );
  }
  return "completed";
}

export async function runChatStream({
  apiUrl,
  context,
  isCurrentRun,
  onStreamStarted,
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
  onStreamStarted?: () => void;
  pdfContextSnapshots: Map<string, ChatPdfContextSnapshot>;
  projectId: string;
  queryClient: QueryClient;
  request: ChatStreamRequest;
  rollbackMessages?: Message[];
  signal: AbortSignal;
  threadId: string;
}): Promise<ChatStreamRunResult> {
  try {
    const contextKey = pdfContextKey(apiUrl, threadId);
    const pdfDelta = buildChatRunContextWithPdfDelta(
      context,
      pdfContextSnapshots.get(contextKey),
    );
    const source = await request(pdfDelta.context, signal);
    if (!isCurrentRun()) {
      return { status: "stale" };
    }
    pdfContextSnapshots.set(contextKey, pdfDelta.nextSnapshot);
    onStreamStarted?.();

    const streamStatus = await consumeChatStream({
      apiUrl,
      isCurrentRun,
      queryClient,
      source,
      threadId,
    });
    if (streamStatus === "stale" || !isCurrentRun()) {
      return { status: "stale" };
    }

    refreshChatThreadMetadata({ apiUrl, projectId, queryClient });
    return { status: "completed" };
  } catch (error) {
    if (isAbortError(error)) {
      return { status: "aborted" };
    }
    if (!isCurrentRun()) {
      return { status: "stale" };
    }
    logApiError("Chat request failed", error);
    if (rollbackMessages) {
      setThreadMessages(queryClient, apiUrl, threadId, rollbackMessages);
    }
    return { error: toError(error), status: "failed" };
  }
}
