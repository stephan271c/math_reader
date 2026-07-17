import {
  deleteProjectChatThread,
  editChatMessage as editChatMessageCommand,
  ensureProjectChatThread,
  forkChatThreadAtMessage,
  getChatThread,
  listChatThreadMessages,
  listProjectChatThreads,
  observeChatThreadEvents,
  regenerateChatResponse,
  startChatRun,
  stopCurrentChatRun,
  updateChatThread,
} from "@/lib/api-client/sdk.gen";
import { createClient } from "@/lib/api-client/client";
import type {
  ActiveSelectionRequest,
  ChatEditRequest,
  ChatForkRequest,
  ChatMessageRead,
  ChatRegenerateRequest,
  ChatRunAdmissionRead,
  ChatRunRequest,
  ChatThreadCreate,
  ChatThreadRead,
  ChatThreadWorkspaceStateRead,
  ChatThreadWorkspaceStateUpdate,
  EnsureProjectChatThreadData,
  GetChatThreadData,
  ForkChatThreadAtMessageData,
  ListProjectChatThreadsData,
  ObserveChatThreadEventsResponse,
  UpdateChatThreadData,
} from "@/lib/api-client/types.gen";
import type { AgentSettingsInput, ChatRunContext } from "@/lib/chat/scope";
import type { ChatThread, PdfChatMessage } from "@/lib/chat/types";
import { ApiError, toApiError } from "@/lib/api/errors";
import {
  decodeCitationContext,
  decodeMessageSelections,
  decodePersistedUiParts,
} from "@/lib/chat/metadata";

export type ChatThreadWorkspaceStateForApi = ChatThreadWorkspaceStateRead;

const CHAT_THREAD_TITLE_MAX_LENGTH = 255;

export type EnsureProjectChatThreadInput = {
  title: string;
  workspaceState?: ChatThreadWorkspaceStateUpdate;
};

export type ChatEditSelectionsMutation =
  | Readonly<{ kind: "preserve" }>
  | Readonly<{ kind: "replace"; selections: ActiveSelectionRequest[] }>
  | Readonly<{ kind: "clear" }>;

export const PRESERVE_CHAT_EDIT_SELECTIONS = {
  kind: "preserve",
} as const satisfies ChatEditSelectionsMutation;

export type ChatThreadRunEvent = ObserveChatThreadEventsResponse;

export type ChatThreadEventConnection = Readonly<{
  events: AsyncIterable<ChatThreadRunEvent>;
}>;

export type ProjectThreadListPagination = NonNullable<
  ListProjectChatThreadsData["query"]
>;

export type ProjectThreadListRequestOptions = Pick<
  RequestInit,
  "cache" | "signal"
> &
  ProjectThreadListPagination;

export type ChatThreadRequestOptions = Pick<RequestInit, "cache" | "signal">;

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
  const selections = decodeMessageSelections(message);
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
  if (thread.workspaceState == null) {
    throw new ApiError(
      "Failed to normalize chat thread response: missing required workspaceState.",
    );
  }
  return {
    ...thread,
    workspaceState: thread.workspaceState,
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

export async function ensureProjectChatThreadForApi(
  apiUrl: string,
  projectId: string,
  threadId: string,
  input: string | EnsureProjectChatThreadInput,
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
    const thread = await ensureProjectChatThread({
      body,
      client: commandClient(apiUrl, "Failed to ensure thread"),
      path: {
        project_id: projectId,
        thread_id: threadId,
      } satisfies EnsureProjectChatThreadData["path"],
      signal,
      throwOnError: true,
    });
    if (thread.id !== threadId || thread.project_id !== projectId) {
      throw new ApiError("Thread creation returned mismatched identity.");
    }
    return normalizeChatThread(thread);
  } catch (error) {
    throw toApiError(error, "Failed to ensure thread");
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

function agentSettingsBody(
  settings: AgentSettingsInput | ChatRunContext,
): Pick<
  ChatRunRequest,
  | "agentApiKey"
  | "agentBaseUrl"
  | "agentModel"
  | "agentProvider"
  | "agentReasoningEffort"
> {
  return {
    agentModel: settings.agentModel || null,
    agentApiKey: settings.agentApiKey || null,
    agentProvider: settings.agentProvider || null,
    agentBaseUrl: settings.agentBaseUrl || null,
    agentReasoningEffort: settings.agentReasoningEffort || null,
  };
}

function runContextBody(context: ChatRunContext) {
  return {
    ...agentSettingsBody(context),
    currentPdfName: context.currentPdfName,
    currentPdfDocumentId: context.currentPdfDocumentId,
    currentPdfPage: context.currentPdfPage,
  };
}

function editSelectionsRequestFields(
  mutation: ChatEditSelectionsMutation,
): Pick<ChatEditRequest, "selections"> {
  switch (mutation.kind) {
    case "preserve":
      return {};
    case "replace":
      return { selections: mutation.selections };
    case "clear":
      return { selections: [] };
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

function validateChatRunAdmissionIdentity(
  admission: ChatRunAdmissionRead,
  expectedThreadId: string,
  expectedHumanMessageId: string,
): ChatRunAdmissionRead {
  if (
    admission.threadId !== expectedThreadId ||
    admission.humanMessageId !== expectedHumanMessageId
  ) {
    throw new ApiError("Chat admission returned mismatched identity.");
  }
  return admission;
}

export type StartChatRunForApiOptions = {
  apiUrl: string;
  context: ChatRunContext;
  humanMessageId: string;
  message: string;
  signal?: AbortSignal;
  threadId: string;
  workspaceState: ChatThreadWorkspaceStateUpdate;
};

export type RegenerateChatResponseForApiOptions = {
  apiUrl: string;
  expectedAssistantMessageId: string | null;
  humanMessageId: string;
  settings: AgentSettingsInput;
  signal?: AbortSignal;
  threadId: string;
};

export type EditChatMessageForApiOptions = {
  apiUrl: string;
  context: ChatRunContext;
  humanMessageId: string;
  message: string;
  selectionsMutation?: ChatEditSelectionsMutation;
  signal?: AbortSignal;
  threadId: string;
  workspaceState: ChatThreadWorkspaceStateUpdate;
};

export async function startChatRunForApi({
  apiUrl,
  context,
  humanMessageId,
  message,
  signal,
  threadId,
  workspaceState,
}: StartChatRunForApiOptions): Promise<ChatRunAdmissionRead> {
  const body: ChatRunRequest = {
    ...runContextBody(context),
    message,
    selections: context.selections,
    message_id: humanMessageId,
    workspaceState,
  };
  try {
    const admission = await startChatRun({
      body,
      client: commandClient(apiUrl, "Failed to start chat response"),
      path: { thread_id: threadId },
      signal,
      throwOnError: true,
    });
    return validateChatRunAdmissionIdentity(
      admission,
      threadId,
      humanMessageId,
    );
  } catch (error) {
    throw toApiError(error, "Failed to start chat response");
  }
}

export async function regenerateChatResponseForApi({
  apiUrl,
  expectedAssistantMessageId,
  humanMessageId,
  settings,
  signal,
  threadId,
}: RegenerateChatResponseForApiOptions): Promise<ChatRunAdmissionRead> {
  const body: ChatRegenerateRequest = {
    ...agentSettingsBody(settings),
    expected_assistant_message_id: expectedAssistantMessageId,
  };
  try {
    const admission = await regenerateChatResponse({
      body,
      client: commandClient(apiUrl, "Failed to regenerate response"),
      path: {
        human_message_id: humanMessageId,
        thread_id: threadId,
      },
      signal,
      throwOnError: true,
    });
    return validateChatRunAdmissionIdentity(
      admission,
      threadId,
      humanMessageId,
    );
  } catch (error) {
    throw toApiError(error, "Failed to regenerate response");
  }
}

export async function editChatMessageForApi({
  apiUrl,
  context,
  humanMessageId,
  message,
  selectionsMutation = PRESERVE_CHAT_EDIT_SELECTIONS,
  signal,
  threadId,
  workspaceState,
}: EditChatMessageForApiOptions): Promise<ChatRunAdmissionRead> {
  const body: ChatEditRequest = {
    ...runContextBody(context),
    message,
    workspaceState,
    ...editSelectionsRequestFields(selectionsMutation),
  };
  try {
    const admission = await editChatMessageCommand({
      body,
      client: commandClient(apiUrl, "Failed to edit chat message"),
      path: {
        human_message_id: humanMessageId,
        thread_id: threadId,
      },
      signal,
      throwOnError: true,
    });
    return validateChatRunAdmissionIdentity(
      admission,
      threadId,
      humanMessageId,
    );
  } catch (error) {
    throw toApiError(error, "Failed to edit chat message");
  }
}

export async function stopCurrentChatRunForApi(
  apiUrl: string,
  threadId: string,
  signal?: AbortSignal,
): Promise<void> {
  try {
    await stopCurrentChatRun({
      client: commandClient(apiUrl, "Failed to stop chat response"),
      path: { thread_id: threadId },
      signal,
      throwOnError: true,
    });
  } catch (error) {
    throw toApiError(error, "Failed to stop chat response");
  }
}

export async function connectChatThreadEventsForApi(
  apiUrl: string,
  threadId: string,
  signal: AbortSignal,
  onConnectionError: (error: Error) => void,
): Promise<ChatThreadEventConnection> {
  const result = await observeChatThreadEvents({
    baseUrl: apiUrl,
    onSseError: (error) =>
      onConnectionError(toApiError(error, "Chat live updates disconnected")),
    path: { thread_id: threadId },
    signal,
    sseMaxRetryAttempts: 1,
  });
  return { events: result.stream };
}
