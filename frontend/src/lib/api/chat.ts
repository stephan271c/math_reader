import {
  createProjectChatThread,
  deleteProjectChatThread,
  forkChatThreadAtMessage,
  getChatThread,
  listChatThreadMessages,
  listProjectChatThreads,
  syncChatThreadMessages,
  updateChatThread,
} from "@/lib/api-client/sdk.gen";
import type {
  ChatForkRequest,
  ChatAssistantHistoryMessageRead,
  ChatHistoryPageRead,
  ChatHistorySyncRead,
  ChatHumanHistoryMessageRead,
  ChatThreadCreate,
  ChatThreadDetailRead,
  ChatThreadSummaryRead,
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
  CreateProjectChatThreadData,
  GetChatThreadData,
  ForkChatThreadAtMessageData,
  ListChatThreadMessagesData,
  ListProjectChatThreadsData,
  SyncChatThreadMessagesData,
  UpdateChatThreadData,
} from "@/lib/api-client/types.gen";
import type {
  ChatThread,
  ChatThreadRenameReceipt,
  ChatThreadSummary,
  PdfChatMessage,
} from "@/lib/chat/types";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { backendClient } from "@/lib/api/client";
import { ApiError, toApiError } from "@/lib/api/errors";
import { publicUiPartsToPdfChatParts } from "@/lib/chat/metadata";
import {
  type CanonicalChatHistoryPage,
  type CanonicalChatHistorySync,
} from "@/lib/chat/threads/history-cache";

export type ChatThreadWorkspaceStateForApi = ChatThreadWorkspaceStateRead;

const CHAT_THREAD_TITLE_MAX_LENGTH = 255;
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

type ChatHistoryMessageWire =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

function toMessage(message: ChatHistoryMessageWire): PdfChatMessage {
  if (message.role === "human") {
    return {
      id: message.id,
      role: "user",
      metadata: {
        ...(message.selections?.length
          ? { selections: message.selections }
          : {}),
      },
      parts: [{ type: "text", text: message.text }],
    };
  }
  const currentPdfDocumentId =
    message.citation_context?.current_pdf_document_id?.trim();
  const assistantCitationContext = currentPdfDocumentId
    ? { current_pdf_document_id: currentPdfDocumentId }
    : undefined;
  return {
    id: message.id,
    role: "assistant",
    metadata: {
      ...(assistantCitationContext
        ? { citation_context: assistantCitationContext }
        : {}),
    },
    parts: publicUiPartsToPdfChatParts(message.parts),
  };
}

function normalizeChatThread(thread: ChatThreadDetailRead): ChatThread {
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
      client: backendClient(apiUrl),
      path: { project_id: projectId },
      query,
      ...(cache ? { cache } : {}),
      ...(signal ? { signal } : {}),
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
      client: backendClient(apiUrl),
      path: { thread_id: threadId } satisfies GetChatThreadData["path"],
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
      client: backendClient(apiUrl),
      headers: {
        "Idempotency-Key": idempotencyKey,
      } satisfies CreateProjectChatThreadData["headers"],
      path: {
        project_id: projectId,
      } satisfies CreateProjectChatThreadData["path"],
      signal,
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
): Promise<ChatThreadRenameReceipt> {
  try {
    const receipt = await updateChatThread({
      client: backendClient(apiUrl),
      body: { title },
      path: { thread_id: threadId } satisfies UpdateChatThreadData["path"],
      signal,
    });
    return {
      id: canonicalThreadId(receipt.id),
      title: receipt.title,
      updated_at: receipt.updated_at,
    };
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
      client: backendClient(apiUrl),
      path: { project_id: projectId, thread_id: threadId },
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
      client: backendClient(apiUrl),
      body: { workspaceState } satisfies ChatForkRequest,
      path: {
        thread_id: threadId,
        assistant_message_id: assistantMessageId,
      } satisfies ForkChatThreadAtMessageData["path"],
      signal,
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

export type ChatHistoryPageRequestOptions = Pick<
  RequestInit,
  "cache" | "signal"
> &
  Readonly<{
    before?: string;
    limit?: number;
  }>;

function requireCanonicalRevision(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new ApiError("Failed to load messages: invalid canonical revision.");
  }
  return value;
}

export async function getChatThreadHistoryPageForApi(
  apiUrl: string,
  threadId: CanonicalThreadId,
  requestOptions: ChatHistoryPageRequestOptions = {},
): Promise<CanonicalChatHistoryPage> {
  const { before, limit, ...transportOptions } = requestOptions;
  try {
    const page: ChatHistoryPageRead = await listChatThreadMessages({
      client: backendClient(apiUrl),
      path: {
        thread_id: threadId,
      } satisfies ListChatThreadMessagesData["path"],
      query: {
        ...(before === undefined ? {} : { before }),
        ...(limit === undefined ? {} : { limit }),
      },
      ...transportOptions,
    });
    return {
      canonicalRevision: requireCanonicalRevision(page.canonical_revision),
      hasMore: page.has_more,
      messages: page.messages.map(toMessage),
      nextCursor: page.next_cursor,
    };
  } catch (error) {
    throw toApiError(error, "Failed to load messages");
  }
}

export async function getChatThreadHistorySyncForApi(
  apiUrl: string,
  threadId: CanonicalThreadId,
  afterRevision: number,
  requestOptions: Pick<RequestInit, "cache" | "signal"> = {},
): Promise<CanonicalChatHistorySync> {
  try {
    const synchronization: ChatHistorySyncRead = await syncChatThreadMessages({
      client: backendClient(apiUrl),
      path: {
        thread_id: threadId,
      } satisfies SyncChatThreadMessagesData["path"],
      query: {
        after_revision: afterRevision,
      } satisfies SyncChatThreadMessagesData["query"],
      ...requestOptions,
    });
    return {
      canonicalRevision: requireCanonicalRevision(
        synchronization.canonical_revision,
      ),
      messages: synchronization.messages.map(toMessage),
      prefixLastMessageId: synchronization.prefix_last_message_id,
      requestedAfterRevision: afterRevision,
    };
  } catch (error) {
    throw toApiError(error, "Failed to synchronize messages");
  }
}
