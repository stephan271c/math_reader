import {
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
} from "@/lib/chat-stream-state";
import type { Message } from "@/lib/chat-types";
import type { SubmitPayload } from "@/providers/Stream";

export function requireSubmitHumanMessage(payload: SubmitPayload): Message {
  const humanMessage = [...payload.messages]
    .reverse()
    .find((message) => message.role === "user");
  if (!humanMessage) {
    throw new Error("Cannot submit chat run: user message is required.");
  }
  return humanMessage;
}

export function startValidatedChatRerun(options: {
  assistantMessageId: string;
  messages: Message[];
  setMessages: (messages: Message[]) => void;
  startRequest: () => void;
}): void {
  const nextMessages = removeMessageAndFollowing(
    options.messages,
    options.assistantMessageId,
  );
  options.setMessages(nextMessages);
  options.startRequest();
}

export function startValidatedChatEdit(options: {
  content: string;
  humanMessageId: string;
  messages: Message[];
  setMessages: (messages: Message[]) => void;
  startRequest: () => void;
}): void {
  const nextMessages = replaceHumanMessageAndRemoveFollowing(
    options.messages,
    options.humanMessageId,
    options.content,
  );
  options.setMessages(nextMessages);
  options.startRequest();
}
