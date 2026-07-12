import type { PdfChatMessage } from "@/lib/chat-types";

export type SubmittedHumanMessage = {
  humanMessage: PdfChatMessage;
  trimmedMessage: string;
};

export function chatMessageTail(messages: PdfChatMessage[]) {
  const tail = messages
    .filter(
      (message) => message.role === "user" || message.role === "assistant",
    )
    .slice(-2);
  const assistant = tail.at(-1)?.role === "assistant" ? tail.at(-1)! : null;
  const human = tail.at(assistant ? -2 : -1);
  return {
    assistant,
    human: human?.role === "user" ? human : null,
  };
}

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

export function prepareSubmittedHumanMessage(
  humanMessage: PdfChatMessage,
): SubmittedHumanMessage | null {
  if (humanMessage.role !== "user") {
    throw new Error("Cannot submit chat run: user message is required.");
  }
  const trimmedMessage = contentToString(humanMessage).trim();
  if (!trimmedMessage) {
    return null;
  }
  return {
    humanMessage,
    trimmedMessage,
  };
}

export function appendSubmittedHumanMessage(
  messages: PdfChatMessage[],
  humanMessage: PdfChatMessage,
): PdfChatMessage[] {
  if (humanMessage.role !== "user") {
    throw new Error("Cannot append chat message: user message is required.");
  }

  return [...messages, humanMessage];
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

export function applyStreamingAssistantSnapshot(
  messages: PdfChatMessage[],
  assistant: PdfChatMessage,
): PdfChatMessage[] {
  if (assistant.parts.length === 0) {
    return messages;
  }
  return upsertStreamingAssistantMessage(messages, assistant);
}
