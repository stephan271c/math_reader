import type { PdfChatMessage } from "./chat-types";

export function contentToString(message: PdfChatMessage): string {
  return message.parts
    .filter(
      (part): part is { type: "text"; text: string } => part.type === "text",
    )
    .map((part) => part.text)
    .join("");
}

export function hasAssistantTextOutput(messages: PdfChatMessage[]): boolean {
  return messages.some(
    (message) => message.role === "assistant" && contentToString(message),
  );
}

export function removeMessageAndFollowing(
  messages: PdfChatMessage[],
  id: string,
): PdfChatMessage[] {
  const index = messages.findIndex((message) => message.id === id);
  if (index < 0) return messages;
  return messages.slice(0, index);
}

export function replaceHumanMessageAndRemoveFollowing(
  messages: PdfChatMessage[],
  id: string,
  content: string,
): PdfChatMessage[] {
  const index = messages.findIndex(
    (message) => message.id === id && message.role === "user",
  );
  if (index < 0) return messages;
  const message = messages[index];
  if (!message || message.role !== "user") return messages;
  return [
    ...messages.slice(0, index),
    {
      ...message,
      parts: [{ type: "text", text: content }],
    },
  ];
}

export function upsertStreamingAssistantMessage(
  messages: PdfChatMessage[],
  assistant: PdfChatMessage,
): PdfChatMessage[] {
  const index = messages.findIndex((message) => message.id === assistant.id);
  if (index < 0) {
    return [...messages, assistant];
  }
  return messages.map((message, itemIndex) =>
    itemIndex === index ? assistant : message,
  );
}
