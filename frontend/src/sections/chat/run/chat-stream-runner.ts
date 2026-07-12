import { readChatSse, type ChatUiMessageStream } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { chatMessageTail } from "@/sections/chat/messages/chat-message-transforms";
import type { ChatRunHandle } from "@/sections/chat/run/chat-run-transport";

export type ChatStreamRequest = (
  context: ChatRunContext,
  signal: AbortSignal,
) => Promise<ChatUiMessageStream>;

export type ChatStreamOperation = Readonly<{
  expectedHumanMessageId: string | null;
  kind: "edit" | "rerun" | "retry-response" | "submit";
  replacedAssistantMessageId?: string | null;
}>;

export type ChatStreamSettlement =
  | Readonly<{ canonical?: Message[]; kind: "completed" }>
  | Readonly<{
      canonical?: Message[];
      error: Error;
      kind: "failed";
    }>
  | Readonly<{
      canonical?: Message[];
      error: Error;
      humanMessageId: string;
      kind: "interrupted";
      provisionalAssistantMessageId: string;
    }>
  | Readonly<{ kind: "retired" }>;

export function toError(error: unknown): Error {
  return error instanceof Error ? error : new Error(String(error));
}

function operationCompleted(
  operation: ChatStreamOperation,
  messages: Message[],
): boolean {
  const { assistant, human } = chatMessageTail(messages);
  return Boolean(
    human?.id === operation.expectedHumanMessageId &&
    assistant &&
    (!operation.replacedAssistantMessageId ||
      !messages.some(
        (message) => message.id === operation.replacedAssistantMessageId,
      )),
  );
}

export async function runChatStream(
  context: ChatRunContext,
  handle: ChatRunHandle,
  request: ChatStreamRequest,
  projectAssistant?: (assistant: Message) => void,
): Promise<void> {
  const source = await request(context, handle.signal);
  if (!handle.canApplyResult()) return;
  for await (const assistant of readChatSse(source)) {
    if (!handle.canApplyResult()) return;
    if (projectAssistant && assistant.parts.length > 0) {
      projectAssistant(assistant);
    }
  }
}

export async function settleChatStreamAttempt({
  context,
  handle,
  listMessages,
  operation,
  projectAssistant,
  request,
}: {
  context: ChatRunContext;
  handle: ChatRunHandle;
  listMessages: (signal: AbortSignal) => Promise<Message[]>;
  operation: ChatStreamOperation;
  projectAssistant: (assistant: Message) => void;
  request: ChatStreamRequest;
}): Promise<ChatStreamSettlement> {
  let provisionalAssistantMessageId: string | null = null;
  let streamError: Error | null = null;
  const projectsLive =
    operation.kind === "submit" || operation.kind === "retry-response";
  await runChatStream(
    context,
    handle,
    request,
    projectsLive
      ? (assistant) => {
          provisionalAssistantMessageId = assistant.id;
          projectAssistant(assistant);
        }
      : undefined,
  ).catch((error) => {
    streamError = toError(error);
  });
  if (!handle.canApplyResult()) return { kind: "retired" };
  if (!streamError && operation.kind === "submit") return { kind: "completed" };

  let canonical: Message[] | undefined;
  let reconciliationError: Error | null = null;
  await listMessages(handle.signal).then(
    (messages) => {
      canonical = messages;
    },
    (error) => {
      reconciliationError = toError(error);
    },
  );
  if (!handle.canApplyResult()) return { kind: "retired" };
  if (canonical && operationCompleted(operation, canonical)) {
    return { canonical, kind: "completed" };
  }

  const error =
    streamError ??
    reconciliationError ??
    new Error("Chat response did not settle canonically.");
  const tail = canonical ? chatMessageTail(canonical) : null;
  if (
    provisionalAssistantMessageId &&
    operation.expectedHumanMessageId &&
    (!canonical ||
      (tail?.human?.id === operation.expectedHumanMessageId && !tail.assistant))
  ) {
    return {
      canonical,
      error,
      humanMessageId: operation.expectedHumanMessageId,
      kind: "interrupted",
      provisionalAssistantMessageId,
    };
  }
  return { canonical, error, kind: "failed" };
}
