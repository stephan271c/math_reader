import {
  createProjectChatThread,
  deleteProjectChatThread,
  listChatThreadMessages,
  listProjectChatThreads,
} from "./api-client/sdk.gen";
import type {
  ChatEditRequest,
  ChatMessageRead,
  ChatRerunRequest,
  ChatRunRequest,
} from "./api-client/types.gen";
import {
  parseJsonEventStream,
  readUIMessageStream,
  uiMessageChunkSchema,
  type UIMessageChunk,
} from "ai";
import { z } from "zod";
import type { ChatRunContext } from "./chat-scope";
import type {
  ChatMessageSelection,
  ChatThread,
  PdfChatMetadata,
  PdfChatMessage,
} from "./chat-types";

export interface ChatUiMessageStream {
  messages: AsyncIterable<PdfChatMessage>;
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

const textStateSchema = z.enum(["streaming", "done"]).optional();
const persistedStepStartPartSchema = z
  .object({ type: z.literal("step-start") })
  .passthrough();
const persistedTextPartSchema = z
  .object({
    type: z.union([z.literal("text"), z.literal("reasoning")]),
    text: z.string(),
    state: textStateSchema,
  })
  .passthrough();
const persistedToolBaseSchema = z
  .object({
    type: z.string().startsWith("tool-"),
    toolCallId: z.string().min(1),
    title: z.string().optional(),
  })
  .passthrough();
function hasOwnKey(value: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

const persistedToolPartSchema = z.union([
  persistedToolBaseSchema.extend({
    state: z.literal("input-streaming"),
    output: z.never().optional(),
    errorText: z.never().optional(),
  }),
  persistedToolBaseSchema
    .extend({
      state: z.literal("input-available"),
      input: z.unknown(),
      output: z.never().optional(),
      errorText: z.never().optional(),
    })
    .refine((part) => hasOwnKey(part, "input")),
  persistedToolBaseSchema
    .extend({
      state: z.literal("output-available"),
      input: z.unknown(),
      output: z.unknown(),
      errorText: z.never().optional(),
    })
    .refine((part) => hasOwnKey(part, "input") && hasOwnKey(part, "output")),
  persistedToolBaseSchema
    .extend({
      state: z.literal("output-error"),
      input: z.unknown(),
      output: z.never().optional(),
      errorText: z.string(),
    })
    .refine((part) => hasOwnKey(part, "input")),
]);
const persistedStatementSearchSourcePartSchema = z
  .object({
    type: z.literal("data-statement-search-source"),
    id: z.string().optional(),
    data: z
      .object({
        toolCallId: z.string().min(1),
      })
      .passthrough(),
  })
  .passthrough();
const persistedUiPartSchema = z.union([
  persistedStepStartPartSchema,
  persistedTextPartSchema,
  persistedToolPartSchema,
  persistedStatementSearchSourcePartSchema,
]);

function isPersistedUiPart(part: unknown): boolean {
  return persistedUiPartSchema.safeParse(part).success;
}

function persistedUiParts(message: ChatMessageRead): PdfChatMessage["parts"] {
  const parts = message.metadata_json?.ui_parts;
  return Array.isArray(parts)
    ? (parts.filter(isPersistedUiPart) as PdfChatMessage["parts"])
    : [];
}

function citationContext(
  message: ChatMessageRead,
): PdfChatMetadata["citation_context"] | undefined {
  const context = message.metadata_json?.citation_context;
  if (typeof context !== "object" || context === null) {
    return undefined;
  }
  const documentId = (context as { current_pdf_document_id?: unknown })
    .current_pdf_document_id;
  return typeof documentId === "string" && documentId.trim()
    ? { current_pdf_document_id: documentId.trim() }
    : undefined;
}

function toMessage(message: ChatMessageRead): PdfChatMessage {
  const selection = messageSelection(message);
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
  const assistantCitationContext = citationContext(message);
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
      ...persistedUiParts(message),
      ...(message.content
        ? ([{ type: "text", text: message.content, state: "done" }] as const)
        : []),
    ],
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
  title: string,
): Promise<ChatThread> {
  try {
    return await createProjectChatThread({
      baseUrl: apiUrl,
      body: { title: defaultThreadTitle(title) },
      path: { project_id: projectId },
      throwOnError: true,
    });
  } catch (error) {
    throw asError(error, "Failed to create thread");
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
    throw asError(error, "Failed to delete thread");
  }
}

function defaultThreadTitle(text: string): string {
  const title = text.trim().replace(/\s+/g, " ");
  return title ? title.slice(0, 80) : "New chat";
}

export async function listChatThreadMessagesForApi(
  apiUrl: string,
  threadId: string,
): Promise<PdfChatMessage[]> {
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

function editRunBody(context: ChatRunContext, message: string): ChatEditRequest {
  return {
    ...rerunRunBody(context),
    message,
  };
}

function streamRunBody(
  context: ChatRunContext,
  message: string,
  humanMessageId?: string,
): ChatRunRequest {
  return {
    ...rerunRunBody(context),
    message,
    selection: context.selection,
    ...(humanMessageId ? { message_id: humanMessageId } : {}),
  };
}

function streamUrl(apiUrl: string, path: string): string {
  return `${apiUrl.replace(/\/$/, "")}/api/v1${path}`;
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
  if (!response.ok) {
    throw new Error((await response.text()) || "Chat stream request failed");
  }
  if (!response.body) {
    throw new Error("Chat stream response body is empty");
  }
  return {
    messages: readUIMessageStream<PdfChatMessage>({
      stream: parseUiMessageChunkStream(response.body),
      terminateOnError: true,
    }),
  };
}

export function readChatSse(
  source: ChatUiMessageStream,
): AsyncIterable<PdfChatMessage> {
  return source.messages;
}

export async function streamChatRun(
  apiUrl: string,
  threadId: string,
  message: string,
  context: ChatRunContext,
  humanMessageId?: string,
  signal?: AbortSignal,
): Promise<ChatUiMessageStream> {
  return postUiMessageStream(
    streamUrl(apiUrl, `/chat/threads/${threadId}/runs/stream`),
    streamRunBody(context, message, humanMessageId),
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
    streamUrl(
      apiUrl,
      `/chat/threads/${threadId}/messages/${assistantMessageId}/rerun/stream`,
    ),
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
): Promise<ChatUiMessageStream> {
  return postUiMessageStream(
    streamUrl(
      apiUrl,
      `/chat/threads/${threadId}/messages/${humanMessageId}/edit/stream`,
    ),
    editRunBody(context, message),
    signal,
  );
}
