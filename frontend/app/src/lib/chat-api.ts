import type {
  ChatMessageRead,
  ChatMessageSelection,
  ChatThread,
  Message,
} from "./chat-types";
import type { ChatRunContext } from "./chat-scope";

async function responseErrorMessage(
  response: Response,
  fallback: string,
): Promise<string> {
  const contentType = response.headers.get("content-type") ?? "";
  try {
    if (contentType.includes("application/json")) {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        return `${fallback}: ${response.status} - ${body.detail}`;
      }
      if (Array.isArray(body.detail)) {
        return `${fallback}: ${response.status} - ${JSON.stringify(body.detail)}`;
      }
    }
    const text = await response.text();
    return text
      ? `${fallback}: ${response.status} - ${text}`
      : `${fallback}: ${response.status}`;
  } catch {
    return `${fallback}: ${response.status}`;
  }
}

function normalizeThread(
  raw: Omit<ChatThread, "thread_id"> & { thread_id?: string },
): ChatThread {
  return {
    ...raw,
    thread_id: raw.thread_id ?? raw.id,
  };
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

export async function fetchChatThreads(
  apiUrl: string,
  projectId: string,
): Promise<ChatThread[]> {
  const response = await fetch(
    `${apiUrl}/api/v1/projects/${projectId}/chat/threads`,
  );
  if (!response.ok) {
    throw new Error(
      await responseErrorMessage(response, "Failed to load threads"),
    );
  }
  const threads = (await response.json()) as Array<
    Omit<ChatThread, "thread_id">
  >;
  return threads.map(normalizeThread);
}

export async function createChatThread(
  apiUrl: string,
  projectId: string,
  documentIds: string[],
): Promise<ChatThread> {
  const response = await fetch(
    `${apiUrl}/api/v1/projects/${projectId}/chat/threads`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document_ids: documentIds }),
    },
  );
  if (!response.ok) {
    throw new Error(
      await responseErrorMessage(response, "Failed to create thread"),
    );
  }
  return normalizeThread(
    (await response.json()) as Omit<ChatThread, "thread_id">,
  );
}

export async function fetchChatMessages(
  apiUrl: string,
  threadId: string,
): Promise<Message[]> {
  const response = await fetch(
    `${apiUrl}/api/v1/chat/threads/${threadId}/messages`,
  );
  if (!response.ok) {
    throw new Error(
      await responseErrorMessage(response, "Failed to load messages"),
    );
  }
  const messages = (await response.json()) as ChatMessageRead[];
  return messages.map((message): Message => {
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
  });
}

export type ChatStreamEvent =
  | { event: "message_start"; data: { id: string } }
  | { event: "step_start"; data: { id: string; title: string } }
  | { event: "step_end"; data: { id: string; title: string } }
  | { event: "text_delta"; data: { delta: string } }
  | { event: "message_end"; data: { id: string; content: string } }
  | { event: "error"; data: { message: string } }
  | { event: "done"; data: Record<string, never> };

export async function* readChatSse(
  response: Response,
): AsyncGenerator<ChatStreamEvent> {
  const reader = response.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const parsed = parseSseBlock(block);
      if (parsed) yield parsed;
      boundary = buffer.indexOf("\n\n");
    }
  }

  if (buffer.trim()) {
    const parsed = parseSseBlock(buffer);
    if (parsed) yield parsed;
  }
}

function parseSseBlock(block: string): ChatStreamEvent | null {
  let event = "";
  let data = "{}";
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) event = line.slice("event: ".length);
    if (line.startsWith("data: ")) data = line.slice("data: ".length);
  }
  if (!event) return null;
  return { event, data: JSON.parse(data) } as ChatStreamEvent;
}

export async function streamChatRun(
  apiUrl: string,
  threadId: string,
  message: string,
  context: ChatRunContext,
  humanMessageId?: string,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await fetch(
    `${apiUrl}/api/v1/chat/threads/${threadId}/runs/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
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
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(
      await responseErrorMessage(response, "Chat request failed"),
    );
  }
  return response;
}

function rewrittenRunBody(
  context: ChatRunContext,
  message?: string,
): Record<string, unknown> {
  return {
    ...(message !== undefined ? { message } : {}),
    document_ids: context.document_ids,
    currentPdfName: context.currentPdfName,
    agentModel: context.agentModel,
    agentApiKey: context.agentApiKey,
    agentProvider: context.agentProvider,
    agentBaseUrl: context.agentBaseUrl,
    agentReasoningEffort: context.agentReasoningEffort,
  };
}

export async function rerunChatMessage(
  apiUrl: string,
  threadId: string,
  assistantMessageId: string,
  context: ChatRunContext,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await fetch(
    `${apiUrl}/api/v1/chat/threads/${threadId}/messages/${assistantMessageId}/rerun/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rewrittenRunBody(context)),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "Chat rerun failed"));
  }
  return response;
}

export async function editChatMessage(
  apiUrl: string,
  threadId: string,
  humanMessageId: string,
  message: string,
  context: ChatRunContext,
  signal?: AbortSignal,
): Promise<Response> {
  const response = await fetch(
    `${apiUrl}/api/v1/chat/threads/${threadId}/messages/${humanMessageId}/edit/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rewrittenRunBody(context, message)),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response, "Chat edit failed"));
  }
  return response;
}
