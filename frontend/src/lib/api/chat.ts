import {
  createProjectChatThread,
  deleteProjectChatThread,
  forkChatThreadAtMessage,
  getChatThread,
  listProjectChatThreads,
  updateChatThread,
} from "@/lib/api-client/sdk.gen";
import { createClient } from "@/lib/api-client/client";
import type {
  ChatForkRequest,
  ChatMessageRead,
  ChatThreadCreate,
  ChatThreadRead,
  ChatThreadSummaryRead,
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
  CreateProjectChatThreadData,
  GetChatThreadData,
  ForkChatThreadAtMessageData,
  ListProjectChatThreadsData,
  UpdateChatThreadData,
} from "@/lib/api-client/types.gen";
import type {
  ChatThread,
  ChatThreadSummary,
  PdfChatMessage,
} from "@/lib/chat/types";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { ApiError, toApiError } from "@/lib/api/errors";
import {
  citationContext,
  messageSelections,
  persistedUiParts,
} from "@/lib/chat/metadata";

export type ChatThreadWorkspaceStateForApi = ChatThreadWorkspaceStateRead;

export type CanonicalChatHistory = Readonly<{
  canonicalRevision: number;
  messages: PdfChatMessage[];
}>;

const CHAT_THREAD_TITLE_MAX_LENGTH = 255;
const CANONICAL_REVISION_HEADER = "x-chat-canonical-revision";
const UUID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export type CreateProjectChatThreadInput = {
  title: string;
  workspaceState?: ChatThreadWorkspaceStateUpdate;
};

export type ProjectThreadListPagination = NonNullable<
  ListProjectChatThreadsData["query"]
>;

export type ProjectThreadListRequestOptions = Pick<
  RequestInit,
  "cache" | "signal"
> &
  Required<Pick<ProjectThreadListPagination, "limit" | "offset">>;

export type ChatThreadRequestOptions = Pick<RequestInit, "cache" | "signal">;

function projectThreadListQuery(
  requestOptions: ProjectThreadListRequestOptions,
): ProjectThreadListPagination {
  return {
    limit: requestOptions.limit,
    offset: requestOptions.offset,
  };
}

function toMessage(message: ChatMessageRead): PdfChatMessage {
  const selections = messageSelections(message);
  if (message.role === "human") {
    return {
      id: message.id,
      role: "user",
      metadata: {
        backend_message_id: message.id,
        ...(selections?.length ? { selections } : {}),
      },
      parts: [{ type: "text", text: message.content }],
    };
  }
  const assistantCitationContext = citationContext(message);
  const persistedParts = persistedUiParts(message);
  const hasPersistedText = persistedParts.some((part) => part.type === "text");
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
      ...persistedParts,
      ...(message.content && !hasPersistedText
        ? ([{ type: "text", text: message.content, state: "done" }] as const)
        : []),
    ],
  };
}

function normalizeChatThread(thread: ChatThreadRead): ChatThread {
  if (thread.workspaceState == null) {
    throw new ApiError(
      "Failed to normalize chat thread response: missing required workspaceState.",
    );
  }
  return {
    ...thread,
    id: canonicalThreadId(thread.id),
    workspaceState: thread.workspaceState,
  };
}

function normalizeChatThreadSummary(
  thread: ChatThreadSummaryRead,
): ChatThreadSummary {
  return {
    ...thread,
    id: canonicalThreadId(thread.id),
  };
}

export async function listProjectChatThreadsForApi(
  apiUrl: string,
  projectId: string,
  requestOptions: ProjectThreadListRequestOptions,
): Promise<ChatThreadSummary[]> {
  const { cache, signal } = requestOptions;
  const query = projectThreadListQuery(requestOptions);
  try {
    const threads = await listProjectChatThreads({
      baseUrl: apiUrl,
      path: { project_id: projectId },
      query,
      ...(cache ? { cache } : {}),
      ...(signal ? { signal } : {}),
      throwOnError: true,
    });
    return threads.map(normalizeChatThreadSummary);
  } catch (error) {
    throw toApiError(error, "Failed to load threads");
  }
}

export async function getChatThreadForApi(
  apiUrl: string,
  threadId: CanonicalThreadId,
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
  idempotencyKey: string,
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
      body,
      client: commandClient(apiUrl, "Failed to create thread"),
      headers: {
        "Idempotency-Key": idempotencyKey,
      } satisfies CreateProjectChatThreadData["headers"],
      path: {
        project_id: projectId,
      } satisfies CreateProjectChatThreadData["path"],
      signal,
      throwOnError: true,
    });
    if (thread.project_id !== projectId) {
      throw new ApiError("Thread creation returned a mismatched project.");
    }
    if (!UUID_PATTERN.test(thread.id)) {
      throw new ApiError("Thread creation returned an invalid canonical UUID.");
    }
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to create thread");
  }
}

export async function updateChatThreadTitleForApi(
  apiUrl: string,
  threadId: CanonicalThreadId,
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
  threadId: CanonicalThreadId,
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
  threadId: CanonicalThreadId,
  assistantMessageId: string,
  workspaceState: ChatThreadWorkspaceStateUpdate,
  signal?: AbortSignal,
): Promise<ChatThread> {
  try {
    const thread = await forkChatThreadAtMessage({
      baseUrl: apiUrl,
      body: { workspaceState } satisfies ChatForkRequest,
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
  threadId: CanonicalThreadId,
  requestOptions: Pick<RequestInit, "cache" | "signal"> = {},
): Promise<CanonicalChatHistory> {
  try {
    const response = await globalThis.fetch(
      `${apiUrl}/api/v1/chat/threads/${threadId}/messages`,
      {
        ...requestOptions,
        headers: { Accept: "application/json" },
      },
    );
    if (!response.ok) {
      throw new ApiError("Failed to load messages", {
        status: response.status,
      });
    }
    const revisionValue = response.headers.get(CANONICAL_REVISION_HEADER);
    const canonicalRevision = Number(revisionValue);
    if (
      revisionValue === null ||
      !Number.isSafeInteger(canonicalRevision) ||
      canonicalRevision < 0
    ) {
      throw new ApiError(
        "Failed to load messages: missing canonical revision.",
      );
    }
    const messages = (await response.json()) as ChatMessageRead[];
    return {
      canonicalRevision,
      messages: messages.map(toMessage),
    };
  } catch (error) {
    throw toApiError(error, "Failed to load messages");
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

function commandClient(apiUrl: string, fallback: string) {
  const client = createClient({ baseUrl: apiUrl });
  client.interceptors.error.use((error, response) =>
    toApiErrorWithStatus(error, fallback, response),
  );
  return client;
}
