import type { ComponentProps } from "react";
import type {
  AssistantChatMessage,
  HumanChatMessage,
  SystemChatMessage,
} from "@/lib/chat-types";
import type { HumanMessage } from "./human";

type Assert<T extends true> = T;
type HumanMessageProps = ComponentProps<typeof HumanMessage>;

type _HumanMessageUsesHumanMessage = Assert<
  HumanMessageProps["message"] extends HumanChatMessage ? true : false
>;
type _HumanMessageAcceptsHumanMessage = Assert<
  HumanChatMessage extends HumanMessageProps["message"] ? true : false
>;
type _HumanMessageRejectsUndefined = Assert<
  undefined extends HumanMessageProps["message"] ? false : true
>;
type _HumanMessageRejectsAssistantMessage = Assert<
  AssistantChatMessage extends HumanMessageProps["message"] ? false : true
>;
type _HumanMessageRejectsSystemMessage = Assert<
  SystemChatMessage extends HumanMessageProps["message"] ? false : true
>;
