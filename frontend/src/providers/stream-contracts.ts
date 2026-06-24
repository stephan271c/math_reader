import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";

export type StateType = {
  messages: Message[];
};

export type SubmitPayload = {
  messages: Message[];
};

export type SubmitOptions = {
  context: ChatRunContext;
  optimisticValues?: (prev: StateType) => StateType;
};

export function requireSubmitHumanMessage(payload: SubmitPayload): Message {
  const humanMessage = [...payload.messages]
    .reverse()
    .find((message) => message.role === "user");
  if (!humanMessage) {
    throw new Error("Cannot submit chat run: user message is required.");
  }
  return humanMessage;
}
