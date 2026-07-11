import {
  createProjectChatThread,
  deleteProjectChatThread,
  forkChatThreadAtMessage,
  getChatThread,
  listChatThreadMessages,
  listProjectChatThreads,
  updateChatThread,
  updateChatThreadWorkspaceState,
} from "./api-client/sdk.gen";
import { createClient } from "./api-client/client";
import type {
  ActiveSelectionRequest,
  ChatEditRequest,
  ChatMessageRead,
  ChatRerunRequest,
  ChatRunRequest,
  ChatThreadCreate,
  ChatThreadRead,
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
  GetChatThreadData,
  ForkChatThreadAtMessageData,
  ListProjectChatThreadsData,
  UpdateChatThreadData,
  UpdateChatThreadWorkspaceStateData,
} from "./api-client/types.gen";
import {
  parseJsonEventStream,
  readUIMessageStream,
  uiMessageChunkSchema,
  type UIMessageChunk,
} from "ai";
import type { ChatRunContext } from "./chat-scope";
import type { ChatThread, PdfChatMessage } from "./chat-types";
import { ApiError, toApiError } from "./api-errors";
import {
  decodeCitationContext,
  decodeMessageSelection,
  decodePersistedUiParts,
} from "./chat-metadata";
import {
  buildEditChatMessageStreamUrl,
  buildRerunChatMessageStreamUrl,
  buildStreamChatRunUrl,
} from "./api-routes";

export type ChatThreadWorkspaceStateForApi = ChatThreadWorkspaceStateRead;
export type ChatThreadWorkspaceStateUpdateForApi =
  ChatThreadWorkspaceStateUpdate;
export type UpdateChatThreadWorkspaceStateResponseForApi =
  ChatThreadWorkspaceStateRead;

const CHAT_THREAD_TITLE_MAX_LENGTH = 255;

export type CreateProjectChatThreadInput = {
  title: string;
  workspaceState?: ChatThreadWorkspaceStateUpdate;
};

export type ChatEditSelectionMutation =
  | Readonly<{ kind: "preserve" }>
  | Readonly<{ kind: "replace"; selection: ActiveSelectionRequest }>
  | Readonly<{ kind: "clear" }>;

export const PRESERVE_CHAT_EDIT_SELECTION = {
  kind: "preserve",
} as const satisfies ChatEditSelectionMutation;

export interface ChatUiMessageStream {
  messages: AsyncIterable<PdfChatMessage>;
  requestId?: string;
}

export type ProjectThreadListPagination = NonNullable<
  ListProjectChatThreadsData["query"]
>;

export type ProjectThreadListRequestOptions = Pick<
  RequestInit,
  "cache" | "signal"
> &
  ProjectThreadListPagination;

export type ChatThreadRequestOptions = Pick<RequestInit, "cache" | "signal">;

const EMPTY_THREAD_WORKSPACE_STATE: ChatThreadWorkspaceStateRead = {
  activeDocumentId: null,
  openDocumentIds: [],
  pageByDocumentId: {},
  schemaVersion: 1,
};

function projectThreadListQuery(
  requestOptions: ProjectThreadListRequestOptions,
): ProjectThreadListPagination | undefined {
  const query: ProjectThreadListPagination = {};
  if (requestOptions.offset !== undefined) {
    query.offset = requestOptions.offset;
  }
  if (requestOptions.limit !== undefined) {
    query.limit = requestOptions.limit;
  }
  return Object.keys(query).length > 0 ? query : undefined;
}

function toMessage(message: ChatMessageRead): PdfChatMessage {
  const selection = decodeMessageSelection(message);
  if (message.role === "human") {
    return {
      id: message.id,
      role: "user",
      metadata: {
        backend_message_id: message.id,
        ...(selection ? { selection } : {}),
      },
      parts: [{ type: "text", text: message.content }],
    };
  }
  const assistantCitationContext = decodeCitationContext(message);
  return {
    id: message.id,
    role: "assistant",
    metadata: {
      backend_message_id: message.id,
      ...(assistantCitationContext
        ? { citation_context: assistantCitationContext }
        : {}),
    },
    parts: [
      ...decodePersistedUiParts(message),
      ...(message.content
        ? ([{ type: "text", text: message.content, state: "done" }] as const)
        : []),
    ],
  };
}

function normalizeChatThread(thread: ChatThreadRead): ChatThread {
  return {
    ...thread,
    workspaceState: thread.workspaceState ?? EMPTY_THREAD_WORKSPACE_STATE,
  };
}

export async function listProjectChatThreadsForApi(
  apiUrl: string,
  projectId: string,
  requestOptions: ProjectThreadListRequestOptions = {},
): Promise<ChatThread[]> {
  const { cache, signal } = requestOptions;
  const query = projectThreadListQuery(requestOptions);
  try {
    const threads = await listProjectChatThreads({
      baseUrl: apiUrl,
      path: { project_id: projectId },
      ...(query ? { query } : {}),
      ...(cache ? { cache } : {}),
      ...(signal ? { signal } : {}),
      throwOnError: true,
    });
    return threads.map(normalizeChatThread);
  } catch (error) {
    throw toApiError(error, "Failed to load threads");
  }
}

export async function getChatThreadForApi(
  apiUrl: string,
  threadId: string,
  requestOptions: ChatThreadRequestOptions = {},
): Promise<ChatThread> {
  try {
    const thread = await getChatThread({
      baseUrl: apiUrl,
      path: { thread_id: threadId } satisfies GetChatThreadData["path"],
      throwOnError: true,
      ...requestOptions,
    });
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to load thread");
  }
}

export async function createProjectChatThreadForApi(
  apiUrl: string,
  projectId: string,
  input: string | CreateProjectChatThreadInput,
  signal?: AbortSignal,
): Promise<ChatThread> {
  const options = typeof input === "string" ? { title: input } : input;
  const body = {
    title: defaultThreadTitle(options.title),
    ...(options.workspaceState
      ? { workspaceState: options.workspaceState }
      : {}),
  } satisfies ChatThreadCreate;

  try {
    const thread = await createProjectChatThread({
      baseUrl: apiUrl,
      body,
      path: { project_id: projectId },
      signal,
      throwOnError: true,
    });
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to create thread");
  }
}

export async function updateChatThreadWorkspaceStateForApi(
  apiUrl: string,
  threadId: string,
  workspaceState: ChatThreadWorkspaceStateUpdateForApi,
  signal?: AbortSignal,
): Promise<UpdateChatThreadWorkspaceStateResponseForApi> {
  const client = createClient({ baseUrl: apiUrl });
  client.interceptors.error.use((error, response) =>
    toApiErrorWithStatus(error, "Failed to update thread workspace", response),
  );
  try {
    return await updateChatThreadWorkspaceState({
      body: workspaceState,
      client,
      path: {
        thread_id: threadId,
      } satisfies UpdateChatThreadWorkspaceStateData["path"],
      signal,
      throwOnError: true,
    });
  } catch (error) {
    throw toApiError(error, "Failed to update thread workspace");
  }
}

export async function updateChatThreadTitleForApi(
  apiUrl: string,
  threadId: string,
  title: string,
  signal?: AbortSignal,
): Promise<ChatThread> {
  try {
    const thread = await updateChatThread({
      baseUrl: apiUrl,
      body: { title },
      path: { thread_id: threadId } satisfies UpdateChatThreadData["path"],
      signal,
      throwOnError: true,
    });
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to rename thread");
  }
}

export async function deleteProjectChatThreadForApi(
  apiUrl: string,
  projectId: string,
  threadId: string,
): Promise<void> {
  try {
    await deleteProjectChatThread({
      baseUrl: apiUrl,
      path: { project_id: projectId, thread_id: threadId },
      throwOnError: true,
    });
  } catch (error) {
    throw toApiError(error, "Failed to delete thread");
  }
}

export async function forkChatThreadAtMessageForApi(
  apiUrl: string,
  threadId: string,
  assistantMessageId: string,
  signal?: AbortSignal,
): Promise<ChatThread> {
  try {
    const thread = await forkChatThreadAtMessage({
      baseUrl: apiUrl,
      path: {
        thread_id: threadId,
        assistant_message_id: assistantMessageId,
      } satisfies ForkChatThreadAtMessageData["path"],
      signal,
      throwOnError: true,
    });
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to fork conversation");
  }
}

function defaultThreadTitle(text: string): string {
  const title = text.trim().replace(/\s+/g, " ");
  return title
    ? Array.from(title).slice(0, CHAT_THREAD_TITLE_MAX_LENGTH).join("")
    : "New chat";
}

export async function listChatThreadMessagesForApi(
  apiUrl: string,
  threadId: string,
  requestOptions: Pick<RequestInit, "cache" | "signal"> = {},
): Promise<PdfChatMessage[]> {
  try {
    const messages = await listChatThreadMessages({
      baseUrl: apiUrl,
      path: { thread_id: threadId },
      throwOnError: true,
      ...requestOptions,
    });
    return messages.map(toMessage);
  } catch (error) {
    throw toApiError(error, "Failed to load messages");
  }
}

function rerunRunBody(context: ChatRunContext): ChatRerunRequest {
  return {
    currentPdfName: context.currentPdfName,
    currentPdfDocumentId: context.currentPdfDocumentId,
    currentPdfPage: context.currentPdfPage,
    agentModel: context.agentModel,
    agentApiKey: context.agentApiKey,
    agentProvider: context.agentProvider,
    agentBaseUrl: context.agentBaseUrl,
    agentReasoningEffort: context.agentReasoningEffort,
  };
}

function editSelectionRequestFields(
  mutation: ChatEditSelectionMutation,
): Pick<ChatEditRequest, "selection"> {
  switch (mutation.kind) {
    case "preserve":
      return {};
    case "replace":
      return { selection: mutation.selection };
    case "clear":
      return { selection: null };
  }
}

function parseUiMessageChunkStream(
  stream: ReadableStream<Uint8Array>,
): ReadableStream<UIMessageChunk> {
  return parseJsonEventStream({
    stream,
    schema: uiMessageChunkSchema,
  }).pipeThrough(
    new TransformStream({
      transform(chunk, controller) {
        if (!chunk.success) {
          throw chunk.error;
        }
        controller.enqueue(chunk.value);
      },
    }),
  );
}

function parseJsonText(text: string): unknown {
  try {
    return text ? JSON.parse(text) : undefined;
  } catch {
    return text;
  }
}

function toApiErrorWithStatus(
  error: unknown,
  fallback: string,
  response?: Response,
): Error {
  const apiError = toApiError(error, fallback);
  if (!response) {
    return apiError;
  }
  if (apiError instanceof ApiError) {
    apiError.status = response.status;
    return apiError;
  }
  return new ApiError(apiError.message, {
    cause: error,
    status: response.status,
  });
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    error.name === "AbortError"
  );
}

async function postUiMessageStream(
  url: string,
  body: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
  signal?: AbortSignal,
): Promise<ChatUiMessageStream> {
  // Streaming uses raw fetch because the AI SDK needs the response body's
  // ReadableStream<Uint8Array>; the generated Hey client consumes responses.
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const requestId = response.headers.get("X-Request-ID") ?? undefined;
  if (!response.ok) {
    throw toApiErrorWithStatus(
      parseJsonText(await response.text()),
      "Chat stream request failed",
      response,
    );
  }
  if (!response.body) {
    throw new ApiError("Chat stream response body is empty", {
      requestId,
    });
  }
  return {
    messages: readUIMessageStream<PdfChatMessage>({
      stream: parseUiMessageChunkStream(response.body),
      terminateOnError: true,
    }),
    ...(requestId ? { requestId } : {}),
  };
}

export async function* readChatSse(
  source: ChatUiMessageStream,
): AsyncIterable<PdfChatMessage> {
  try {
    for await (const message of source.messages) {
      yield message;
    }
  } catch (error) {
    if (
      source.requestId &&
      !(error instanceof ApiError) &&
      !isAbortError(error)
    ) {
      const message =
        error instanceof Error ? error.message : "Chat stream read failed";
      throw new ApiError(message, {
        cause: error,
        requestId: source.requestId,
      });
    }
    throw error;
  }
}

export async function streamChatRun(
  apiUrl: string,
  threadId: string,
  message: string,
  context: ChatRunContext,
  humanMessageId?: string,
  signal?: AbortSignal,
): Promise<ChatUiMessageStream> {
  const body: ChatRunRequest = {
    ...rerunRunBody(context),
    message,
    selection: context.selection,
    ...(humanMessageId ? { message_id: humanMessageId } : {}),
  };

  return postUiMessageStream(
    buildStreamChatRunUrl(apiUrl, { thread_id: threadId }),
    body,
    signal,
  );
}

export async function rerunChatMessage(
  apiUrl: string,
  threadId: string,
  assistantMessageId: string,
  context: ChatRunContext,
  signal?: AbortSignal,
): Promise<ChatUiMessageStream> {
  return postUiMessageStream(
    buildRerunChatMessageStreamUrl(apiUrl, {
      assistant_message_id: assistantMessageId,
      thread_id: threadId,
    }),
    rerunRunBody(context),
    signal,
  );
}

export async function editChatMessage(
  apiUrl: string,
  threadId: string,
  humanMessageId: string,
  message: string,
  context: ChatRunContext,
  signal?: AbortSignal,
  selectionMutation: ChatEditSelectionMutation = PRESERVE_CHAT_EDIT_SELECTION,
): Promise<ChatUiMessageStream> {
  const body: ChatEditRequest = {
    ...rerunRunBody(context),
    message,
    ...editSelectionRequestFields(selectionMutation),
  };

  return postUiMessageStream(
    buildEditChatMessageStreamUrl(apiUrl, {
      human_message_id: humanMessageId,
      thread_id: threadId,
    }),
    body,
    signal,
  );
}
