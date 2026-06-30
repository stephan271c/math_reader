import type { PdfChatMessage } from "@/lib/chat-types";

export type SubmittedHumanMessage = {
  humanMessage: PdfChatMessage;
  pendingMessages: PdfChatMessage[];
  trimmedMessage: string;
};

export type MessageRollbackPlan = {
  nextMessages: PdfChatMessage[];
  rollbackMessages: PdfChatMessage[];
};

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
    pendingMessages: [humanMessage],
    trimmedMessage,
  };
}

export function appendOrReplaceHumanMessage(
  messages: PdfChatMessage[],
  humanMessage: PdfChatMessage,
): PdfChatMessage[] {
  if (humanMessage.role !== "user") {
    throw new Error("Cannot append chat message: user message is required.");
  }

  const index = messages.findIndex((message) => message.id === humanMessage.id);
  if (index < 0) {
    return [...messages, humanMessage];
  }

  return messages.map((message, itemIndex) =>
    itemIndex === index ? humanMessage : message,
  );
}

export function removeMessageAndFollowing(
  messages: PdfChatMessage[],
  id: string,
): PdfChatMessage[] {
  const index = messages.findIndex((message) => message.id === id);
  const message = index >= 0 ? messages[index] : undefined;
  if (!message || message.role !== "assistant") {
    throw new Error(
      `Cannot rerun chat message: assistant message "${id}" is not in current state.`,
    );
  }
  return messages.slice(0, index);
}

export function replaceHumanMessageAndRemoveFollowing(
  messages: PdfChatMessage[],
  id: string,
  content: string,
): PdfChatMessage[] {
  const index = messages.findIndex((message) => message.id === id);
  const message = index >= 0 ? messages[index] : undefined;
  if (!message || message.role !== "user") {
    throw new Error(
      `Cannot edit chat message: user message "${id}" is not in current state.`,
    );
  }
  return [
    ...messages.slice(0, index),
    {
      ...message,
      parts: [{ type: "text", text: content }],
    },
  ];
}

export function planRerunMessages(
  messages: PdfChatMessage[],
  assistantMessageId: string,
): MessageRollbackPlan {
  return {
    nextMessages: removeMessageAndFollowing(messages, assistantMessageId),
    rollbackMessages: messages,
  };
}

export function planEditMessages(
  messages: PdfChatMessage[],
  humanMessageId: string,
  message: string,
): (MessageRollbackPlan & { trimmedMessage: string }) | null {
  const trimmedMessage = message.trim();
  if (!trimmedMessage) {
    return null;
  }
  return {
    nextMessages: replaceHumanMessageAndRemoveFollowing(
      messages,
      humanMessageId,
      trimmedMessage,
    ),
    rollbackMessages: messages,
    trimmedMessage,
  };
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
