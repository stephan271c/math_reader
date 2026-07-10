import type { QueryClient } from "@tanstack/react-query";

import {
  listChatThreadMessagesForApi,
  readChatSse,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import { ApiError } from "@/lib/api-errors";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/messages/chat-message-cache";
import { applyStreamingAssistantSnapshot } from "@/sections/chat/messages/chat-message-transforms";
import { logApiError } from "@/lib/frontend-logger";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";
import type { ChatRunHandle } from "@/sections/chat/run/chat-run-transport";

export type ChatStreamRequest = (
  context: ChatRunContext,
  signal: AbortSignal,
) => Promise<ChatUiMessageStream>;

export type ChatStreamProjection = "live" | "canonical-after-completion";

export type ChatStreamRecovery = Readonly<{
  isCompleted: (canonicalMessages: Message[]) => boolean;
  retryRequest: (
    context: ChatRunContext,
    signal: AbortSignal,
    canonicalMessages: Message[],
  ) => Promise<ChatUiMessageStream>;
}>;

const MAX_AUTOMATIC_STREAM_RETRIES = 2;
const STREAM_RETRY_DELAYS_MS = [0, 250] as const;

export function toError(error: unknown): Error {
  return error instanceof Error ? error : new Error(String(error));
}

export function refreshChatThreadMetadata({
  handle,
  queryClient,
}: {
  handle: ChatRunHandle;
  queryClient: QueryClient;
}): void {
  const { apiUrl, projectId } = handle.scope;
  void invalidateProjectThreads(queryClient, { apiUrl, projectId }).catch(
    (error) => {
      logApiError("Failed to refresh threads", error);
    },
  );
}

export async function consumeLiveChatStream({
  handle,
  queryClient,
  source,
}: {
  handle: ChatRunHandle;
  queryClient: QueryClient;
  source: ChatUiMessageStream;
}): Promise<void> {
  const { apiUrl, threadId } = handle.scope;
  for await (const assistant of readChatSse(source)) {
    if (!handle.canApplyResult()) {
      return;
    }
    patchThreadMessages(queryClient, apiUrl, threadId, (currentMessages) =>
      applyStreamingAssistantSnapshot(currentMessages, assistant),
    );
  }
}

async function drainChatStream({
  handle,
  source,
}: {
  handle: ChatRunHandle;
  source: ChatUiMessageStream;
}): Promise<void> {
  for await (const _assistant of readChatSse(source)) {
    if (!handle.canApplyResult()) {
      return;
    }
  }
}

async function fetchCanonicalThreadMessages({
  handle,
}: {
  handle: ChatRunHandle;
}): Promise<Message[] | null> {
  if (!handle.canApplyResult()) {
    return null;
  }
  const { apiUrl, threadId } = handle.scope;
  return listChatThreadMessagesForApi(apiUrl, threadId, {
    cache: "no-store",
    signal: handle.signal,
  });
}

function installCanonicalThreadMessages({
  canonicalMessages,
  handle,
  queryClient,
}: {
  canonicalMessages: Message[];
  handle: ChatRunHandle;
  queryClient: QueryClient;
}): void {
  if (!handle.canApplyResult()) {
    return;
  }
  const { apiUrl, threadId } = handle.scope;
  setThreadMessages(queryClient, apiUrl, threadId, canonicalMessages);
}

function isRetryableStreamError(error: Error): boolean {
  if (error instanceof TypeError || error.name === "AbortError") {
    return true;
  }
  if (!(error instanceof ApiError)) {
    return error.cause instanceof Error && error.cause !== error
      ? isRetryableStreamError(error.cause)
      : false;
  }
  if (error.status === undefined) {
    return true;
  }
  return (
    error.status === 408 ||
    error.status === 409 ||
    error.status === 425 ||
    error.status === 429
  );
}

function abortError(): DOMException {
  return new DOMException("The chat request was aborted.", "AbortError");
}

function waitForAbortableDelay(
  delayMs: number,
  signal: AbortSignal,
): Promise<void> {
  if (signal.aborted) {
    return Promise.reject(abortError());
  }
  if (delayMs === 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timer = globalThis.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, delayMs);
    const onAbort = () => {
      globalThis.clearTimeout(timer);
      reject(abortError());
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function waitUntilOnline(signal: AbortSignal): Promise<void> {
  if (signal.aborted) {
    return Promise.reject(abortError());
  }
  if (
    typeof window === "undefined" ||
    typeof navigator === "undefined" ||
    navigator.onLine
  ) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const settle = () => {
      window.removeEventListener("online", onOnline);
      signal.removeEventListener("abort", onAbort);
    };
    const onOnline = () => {
      settle();
      resolve();
    };
    const onAbort = () => {
      settle();
      reject(abortError());
    };
    window.addEventListener("online", onOnline, { once: true });
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function waitBeforeRetry(
  retryIndex: number,
  signal: AbortSignal,
): Promise<void> {
  await waitUntilOnline(signal);
  await waitForAbortableDelay(
    STREAM_RETRY_DELAYS_MS[retryIndex] ?? STREAM_RETRY_DELAYS_MS.at(-1) ?? 0,
    signal,
  );
}

async function fetchCanonicalMessagesForRecovery(
  handle: ChatRunHandle,
): Promise<Message[] | null> {
  let lastError: Error | null = null;
  for (
    let fetchAttempt = 0;
    fetchAttempt <= MAX_AUTOMATIC_STREAM_RETRIES;
    fetchAttempt += 1
  ) {
    if (fetchAttempt > 0) {
      await waitBeforeRetry(fetchAttempt - 1, handle.signal);
    } else {
      await waitUntilOnline(handle.signal);
    }
    try {
      return await fetchCanonicalThreadMessages({ handle });
    } catch (error) {
      lastError = toError(error);
      if (!handle.canApplyResult() || !isRetryableStreamError(lastError)) {
        throw lastError;
      }
    }
  }
  throw lastError ?? new Error("Failed to reconcile chat messages.");
}

async function projectChatStream({
  handle,
  projection,
  queryClient,
  source,
}: {
  handle: ChatRunHandle;
  projection: ChatStreamProjection;
  queryClient: QueryClient;
  source: ChatUiMessageStream;
}): Promise<void> {
  if (projection === "live") {
    await consumeLiveChatStream({ handle, queryClient, source });
    return;
  }
  await drainChatStream({ handle, source });
  let canonicalMessages: Message[] | null;
  try {
    canonicalMessages = await fetchCanonicalThreadMessages({ handle });
  } catch (error) {
    throw new Error(
      `Failed to refresh messages after chat replacement: ${toError(error).message}`,
      { cause: error },
    );
  }
  if (canonicalMessages) {
    installCanonicalThreadMessages({
      canonicalMessages,
      handle,
      queryClient,
    });
  }
}

export async function runChatStream({
  context,
  handle,
  projection,
  queryClient,
  recovery,
  request,
}: {
  context: ChatRunContext;
  handle: ChatRunHandle;
  projection: ChatStreamProjection;
  queryClient: QueryClient;
  recovery?: ChatStreamRecovery;
  request: ChatStreamRequest;
}): Promise<void> {
  const { signal } = handle;
  let nextRequest: ChatStreamRequest = request;
  let automaticRetryCount = 0;

  while (handle.canApplyResult()) {
    let streamError: Error;
    try {
      const source = await nextRequest(context, signal);
      await projectChatStream({ handle, projection, queryClient, source });
      if (handle.canApplyResult()) {
        refreshChatThreadMetadata({ handle, queryClient });
      }
      return;
    } catch (error) {
      if (!handle.canApplyResult()) {
        return;
      }
      streamError = toError(error);
    }

    if (!recovery) {
      throw streamError;
    }
    if (!isRetryableStreamError(streamError)) {
      throw streamError;
    }

    let canonicalMessages: Message[];
    if (!handle.canApplyResult()) {
      return;
    }
    try {
      const fetchedMessages = await fetchCanonicalMessagesForRecovery(handle);
      if (!fetchedMessages) {
        return;
      }
      canonicalMessages = fetchedMessages;
    } catch {
      if (!handle.canApplyResult()) {
        return;
      }
      throw streamError;
    }

    installCanonicalThreadMessages({
      canonicalMessages,
      handle,
      queryClient,
    });
    if (recovery.isCompleted(canonicalMessages)) {
      refreshChatThreadMetadata({ handle, queryClient });
      return;
    }

    if (automaticRetryCount >= MAX_AUTOMATIC_STREAM_RETRIES) {
      throw streamError;
    }

    await waitBeforeRetry(automaticRetryCount, signal);
    nextRequest = (nextContext, nextSignal) =>
      recovery.retryRequest(nextContext, nextSignal, canonicalMessages);
    automaticRetryCount += 1;
  }
}
