import type { Message } from "@/lib/chat/types";

type RenderableMessageRole = "assistant" | "user";
type RenderableMessage = Extract<Message, { role: RenderableMessageRole }>;

export function requireRenderableMessageId(
  message: RenderableMessage,
): string {
  const id = message.id;
  if (typeof id !== "string" || !id.trim()) {
    throw new Error(
      `Chat rendering invariant violated: ${message.role} message is missing a stable id.`,
    );
  }
  return id;
}

export function latestRenderableMessageId(
  messages: Message[],
  role: RenderableMessageRole,
): string | undefined {
  const message = [...messages].reverse().find(
    (candidate): candidate is RenderableMessage => candidate.role === role,
  );
  return message ? requireRenderableMessageId(message) : undefined;
}
