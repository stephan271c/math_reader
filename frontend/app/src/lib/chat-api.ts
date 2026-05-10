import {
  createProjectChatThread,
  editChatMessageStream,
  listChatThreadMessages,
  listProjectChatThreads,
  rerunChatMessageStream,
  streamChatRun as streamChatRunRequest,
} from "./api-client/sdk.gen";
import type {
  ChatEditRequest,
  ChatMessageRead,
  ChatRerunRequest,
  ChatThreadRead,
} from "./api-client/types.gen";
import type { ServerSentEventsResult, StreamEvent } from "./api-client/core/serverSentEvents.gen";
import type { ChatRunContext } from "./chat-scope";
import type {
  ChatMessageSelection,
  ChatThread,
  Message,
} from "./chat-types";

type QueueState<T> = {
  closed: boolean;
  error: unknown;
  items: T[];
  waiters: Array<() => void>;
};

export interface ChatSseStream {
  events: AsyncGenerator<ChatStreamEvent>;
}

function createAsyncQueue<T>() {
  const state: QueueState<T> = {
    closed: false,
    error: undefined,
    items: [],
    waiters: [],
  };

  const wake = () => {
    const waiters = state.waiters.splice(0);
    waiters.forEach((waiter) => waiter());
  };

  return {
    close() {
      state.closed = true;
      wake();
    },
    fail(error: unknown) {
      state.error = error;
      state.closed = true;
      wake();
    },
    push(item: T) {
      if (state.closed) return;
      state.items.push(item);
      wake();
    },
    async *iterate(): AsyncGenerator<T> {
      while (true) {
        if (state.items.length > 0) {
          yield state.items.shift() as T;
          continue;
        }
        if (state.error) {
          throw asError(state.error, "Chat stream failed");
        }
        if (state.closed) {
          return;
        }
        await new Promise<void>((resolve) => state.waiters.push(resolve));
      }
    },
  };
}

function asError(error: unknown, fallback: string): Error {
  if (error instanceof Error) return error;
  if (
    error &&
    typeof error === "object" &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  ) {
    const abortError = new Error("The chat request was aborted.");
    abortError.name = "AbortError";
    return abortError;
  }
  if (typeof error === "string" && error) return new Error(error);
  if (
    error &&
    typeof error === "object" &&
    "detail" in error &&
    typeof (error as { detail?: unknown }).detail === "string"
  ) {
    return new Error((error as { detail: string }).detail);
  }
  try {
    return new Error(`${fallback}: ${JSON.stringify(error)}`);
  } catch {
    return new Error(fallback);
  }
}

function messageSelection(
  message: ChatMessageRead,
): ChatMessageSelection | undefined {
  const selection = message.metadata_json?.selection;
  if (
    message.role !== "human" ||
    typeof selection !== "object" ||
    selection === null
  ) {
    return undefined;
  }
  return selection as ChatMessageSelection;
}

function toMessage(message: ChatMessageRead): Message {
  const selection = messageSelection(message);
  if (message.role === "human") {
    return {
      id: message.id,
      type: "human",
      content: message.content,
      ...(selection ? { metadata: { selection } } : {}),
    };
  }
  return {
    id: message.id,
    type: "ai",
    content: message.content,
  };
}

export async function listProjectChatThreadsForApi(
  apiUrl: string,
  projectId: string,
): Promise<ChatThread[]> {
  try {
    return await listProjectChatThreads({
      baseUrl: apiUrl,
      path: { project_id: projectId },
      throwOnError: true,
    });
  } catch (error) {
    throw asError(error, "Failed to load threads");
  }
}

export async function createProjectChatThreadForApi(
  apiUrl: string,
  projectId: string,
  documentIds: string[],
): Promise<ChatThread> {
  try {
    return await createProjectChatThread({
      baseUrl: apiUrl,
      body: { document_ids: documentIds },
      path: { project_id: projectId },
      throwOnError: true,
    });
  } catch (error) {
    throw asError(error, "Failed to create thread");
  }
}

export async function listChatThreadMessagesForApi(
  apiUrl: string,
  threadId: string,
): Promise<Message[]> {
  try {
    const messages = await listChatThreadMessages({
      baseUrl: apiUrl,
      path: { thread_id: threadId },
      throwOnError: true,
    });
    return messages.map(toMessage);
  } catch (error) {
    throw asError(error, "Failed to load messages");
  }
}

export type ChatStreamEvent =
  | { event: "message_start"; data: { id: string } }
  | { event: "step_start"; data: { id: string; title: string } }
  | { event: "step_end"; data: { id: string; title: string } }
  | { event: "text_delta"; data: { delta: string } }
  | { event: "message_end"; data: { id: string; content: string } }
  | { event: "error"; data: { message: string } }
  | { event: "done"; data: Record<string, never> };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function stringField(value: Record<string, unknown>, key: string): string {
  const field = value[key];
  return typeof field === "string" ? field : "";
}

function toChatStreamEvent(event: StreamEvent<unknown>): ChatStreamEvent | null {
  const data = isRecord(event.data) ? event.data : {};
  switch (event.event) {
    case "message_start":
      return { event: "message_start", data: { id: stringField(data, "id") } };
    case "step_start":
      return {
        event: "step_start",
        data: {
          id: stringField(data, "id"),
          title: stringField(data, "title"),
        },
      };
    case "step_end":
      return {
        event: "step_end",
        data: {
          id: stringField(data, "id"),
          title: stringField(data, "title"),
        },
      };
    case "text_delta":
      return {
        event: "text_delta",
        data: { delta: stringField(data, "delta") },
      };
    case "message_end":
      return {
        event: "message_end",
        data: {
          id: stringField(data, "id"),
          content: stringField(data, "content"),
        },
      };
    case "error":
      return {
        event: "error",
        data: { message: stringField(data, "message") },
      };
    case "done":
      return { event: "done", data: {} };
    default:
      return null;
  }
}

function rerunRunBody(context: ChatRunContext): ChatRerunRequest {
  return {
    document_ids: context.document_ids,
    currentPdfName: context.currentPdfName,
    agentModel: context.agentModel,
    agentApiKey: context.agentApiKey,
    agentProvider: context.agentProvider,
    agentBaseUrl: context.agentBaseUrl,
    agentReasoningEffort: context.agentReasoningEffort,
  };
}

function editRunBody(context: ChatRunContext, message: string): ChatEditRequest {
  return {
    ...rerunRunBody(context),
    message,
  };
}

async function createChatSseStream(
  start: (callbacks: {
    onSseError: (error: unknown) => void;
    onSseEvent: (event: StreamEvent<unknown>) => void;
  }) => Promise<ServerSentEventsResult<unknown, unknown>>,
): Promise<ChatSseStream> {
  const queue = createAsyncQueue<ChatStreamEvent>();
  let streamError: unknown;
  const result = await start({
    onSseError: (error) => {
      streamError = error;
    },
    onSseEvent: (event) => {
      const parsed = toChatStreamEvent(event);
      if (parsed) queue.push(parsed);
    },
  });

  void (async () => {
    try {
      for await (const _ of result.stream) {
        // Draining the generated stream drives Hey API's SSE parser.
      }
      if (streamError) {
        throw streamError;
      }
      queue.close();
    } catch (error) {
      queue.fail(error);
    }
  })();

  return { events: queue.iterate() };
}

export function readChatSse(source: ChatSseStream): AsyncGenerator<ChatStreamEvent> {
  return source.events;
}

export async function streamChatRun(
  apiUrl: string,
  threadId: string,
  message: string,
  context: ChatRunContext,
  humanMessageId?: string,
  signal?: AbortSignal,
): Promise<ChatSseStream> {
  return createChatSseStream((callbacks) =>
    streamChatRunRequest({
      ...callbacks,
      baseUrl: apiUrl,
      body: {
        message,
        ...(humanMessageId ? { message_id: humanMessageId } : {}),
        document_ids: context.document_ids,
        selection: context.selection,
        currentPdfName: context.currentPdfName,
        agentModel: context.agentModel,
        agentApiKey: context.agentApiKey,
        agentProvider: context.agentProvider,
        agentBaseUrl: context.agentBaseUrl,
        agentReasoningEffort: context.agentReasoningEffort,
      },
      path: { thread_id: threadId },
      signal,
      sseMaxRetryAttempts: 1,
    }),
  );
}

export async function rerunChatMessage(
  apiUrl: string,
  threadId: string,
  assistantMessageId: string,
  context: ChatRunContext,
  signal?: AbortSignal,
): Promise<ChatSseStream> {
  return createChatSseStream((callbacks) =>
    rerunChatMessageStream({
      ...callbacks,
      baseUrl: apiUrl,
      body: rerunRunBody(context),
      path: {
        thread_id: threadId,
        assistant_message_id: assistantMessageId,
      },
      signal,
      sseMaxRetryAttempts: 1,
    }),
  );
}

export async function editChatMessage(
  apiUrl: string,
  threadId: string,
  humanMessageId: string,
  message: string,
  context: ChatRunContext,
  signal?: AbortSignal,
): Promise<ChatSseStream> {
  return createChatSseStream((callbacks) =>
    editChatMessageStream({
      ...callbacks,
      baseUrl: apiUrl,
      body: editRunBody(context, message),
      path: {
        thread_id: threadId,
        human_message_id: humanMessageId,
      },
      signal,
      sseMaxRetryAttempts: 1,
    }),
  );
}
