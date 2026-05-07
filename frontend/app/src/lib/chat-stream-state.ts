import type { Message } from "./chat-types";

export function contentToString(content: Message["content"]): string {
  if (typeof content === "string") return content;
  return content
    .filter(
      (item): item is { type: "text"; text: string } => item.type === "text",
    )
    .map((item) => item.text)
    .join("");
}

export function ensureAssistantMessage(
  messages: Message[],
  id: string,
): Message[] {
  if (messages.some((message) => message.id === id && message.type === "ai")) {
    return messages;
  }
  return [...messages, { id, type: "ai", content: "" }];
}

export function appendAssistantText(
  messages: Message[],
  id: string,
  delta: string,
): Message[] {
  const existing = messages.some(
    (message) => message.id === id && message.type === "ai",
  );
  if (!existing) {
    return [...messages, { id, type: "ai", content: delta }];
  }
  return messages.map((message) => {
    if (message.id !== id || message.type !== "ai") return message;
    return {
      ...message,
      content: `${contentToString(message.content)}${delta}`,
    };
  });
}

export function finalizeAssistantMessage(
  messages: Message[],
  currentId: string,
  finalId: string,
  content: string,
): Message[] {
  const existing = messages.some(
    (message) => message.id === currentId && message.type === "ai",
  );
  if (!existing && content) {
    return [...messages, { id: finalId, type: "ai", content }];
  }
  return messages.map((message) =>
    message.id === currentId && message.type === "ai"
      ? { ...message, id: finalId, content }
      : message,
  );
}

export function upsertStep(
  messages: Message[],
  id: string,
  title: string,
  status: "in_progress" | "completed",
): Message[] {
  const existing = messages.find(
    (message) => message.id === id && message.type === "tool",
  );
  if (existing) {
    return messages.map((message) =>
      message.id === id && message.type === "tool"
        ? {
            ...message,
            content: status === "completed" ? "Completed" : "In progress",
            metadata: { stepTitle: title, stepStatus: status },
          }
        : message,
    );
  }
  return [
    ...messages,
    {
      id,
      type: "tool",
      name: title,
      tool_call_id: id,
      content: status === "completed" ? "Completed" : "In progress",
      metadata: { stepTitle: title, stepStatus: status },
    },
  ];
}

export function hasAssistantTextOutput(messages: Message[]): boolean {
  return messages.some((message) => {
    if (message.type === "ai" && contentToString(message.content)) return true;
    return false;
  });
}

export function removeMessageAndFollowing(
  messages: Message[],
  id: string,
): Message[] {
  const index = messages.findIndex((message) => message.id === id);
  if (index < 0) return messages;
  return messages.slice(0, index);
}

export function replaceHumanMessageAndRemoveFollowing(
  messages: Message[],
  id: string,
  content: string,
): Message[] {
  const index = messages.findIndex(
    (message) => message.id === id && message.type === "human",
  );
  if (index < 0) return messages;
  const message = messages[index];
  if (!message || message.type !== "human") return messages;
  return [
    ...messages.slice(0, index),
    {
      ...message,
      content,
    },
  ];
}
