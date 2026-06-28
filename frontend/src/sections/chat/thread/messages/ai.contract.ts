import type { ComponentProps } from "react";
import type {
  AssistantChatMessage,
  HumanChatMessage,
  SystemChatMessage,
} from "@/lib/chat-types";
import type { AssistantMessage } from "./ai";

type Assert<T extends true> = T;
type AssistantMessageProps = ComponentProps<typeof AssistantMessage>;

type _AssistantMessageUsesAssistantMessage = Assert<
  AssistantMessageProps["message"] extends AssistantChatMessage ? true : false
>;
type _AssistantMessageAcceptsAssistantMessage = Assert<
  AssistantChatMessage extends AssistantMessageProps["message"] ? true : false
>;
type _AssistantMessageRejectsUndefined = Assert<
  undefined extends AssistantMessageProps["message"] ? false : true
>;
type _AssistantMessageRejectsUserMessage = Assert<
  HumanChatMessage extends AssistantMessageProps["message"] ? false : true
>;
type _AssistantMessageRejectsSystemMessage = Assert<
  SystemChatMessage extends AssistantMessageProps["message"] ? false : true
>;
