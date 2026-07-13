import type { PdfChatMessage } from "@/lib/chat-types";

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
