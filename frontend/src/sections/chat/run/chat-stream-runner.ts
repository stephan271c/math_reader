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
} from "@/sections/chat/messages/chat-message-cache";
import { applyStreamingAssistantSnapshot } from "@/sections/chat/messages/chat-message-transforms";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";
import type {
  ChatRunResultOwnership,
  ChatRunStreamOwnership,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";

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

export function pdfContextKey({
  apiUrl,
  threadId,
}: ThreadChatRunScope): string {
  return `${apiUrl}\u0000${threadId}`;
}

export function refreshChatThreadMetadata({
  queryClient,
  ownership,
}: {
  queryClient: QueryClient;
  ownership: ChatRunResultOwnership;
}): void {
  const { apiUrl, projectId } = ownership.scope;
  void invalidateProjectThreads(queryClient, { apiUrl, projectId }).catch(
    (error) => {
      logApiError("Failed to refresh threads", error);
    },
  );
}

export async function consumeChatStream({
  ownership,
  queryClient,
  source,
}: {
  ownership: ChatRunResultOwnership;
  queryClient: QueryClient;
  source: ChatUiMessageStream;
}): Promise<void> {
  const { apiUrl, threadId } = ownership.scope;
  for await (const assistant of readChatSse(source)) {
    if (!ownership.canApplyResult()) {
      return;
    }
    patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
      applyStreamingAssistantSnapshot(currentMessages, assistant),
    );
  }
}

export async function runChatStream({
  context,
  ownership,
  pdfContextSnapshots,
  queryClient,
  request,
  rollbackMessages,
}: {
  context: ChatRunContext;
  ownership: ChatRunStreamOwnership;
  pdfContextSnapshots: Map<string, ChatPdfContextSnapshot>;
  queryClient: QueryClient;
  request: ChatStreamRequest;
  rollbackMessages?: Message[];
}): Promise<void> {
  const { signal } = ownership;
  const { apiUrl, threadId } = ownership.scope;
  try {
    const contextKey = pdfContextKey(ownership.scope);
    const pdfDelta = buildChatRunContextWithPdfDelta(
      context,
      pdfContextSnapshots.get(contextKey),
    );
    const source = await request(pdfDelta.context, signal);
    if (!ownership.canApplyResult() || signal.aborted) {
      return;
    }
    pdfContextSnapshots.set(contextKey, pdfDelta.nextSnapshot);

    await consumeChatStream({
      ownership,
      queryClient,
      source,
    });
    if (!ownership.canApplyResult() || signal.aborted) {
      return;
    }

    refreshChatThreadMetadata({ ownership, queryClient });
  } catch (error) {
    if (isAbortError(error) || signal.aborted) {
      return;
    }
    if (!ownership.canApplyResult()) {
      return;
    }
    if (rollbackMessages) {
      setThreadMessages(queryClient, apiUrl, threadId, rollbackMessages);
    }
    throw toError(error);
  }
}
