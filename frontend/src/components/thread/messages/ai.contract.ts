import type { ComponentProps } from "react";
import type { Message } from "@/lib/chat-types";
import type { AssistantMessage } from "./ai";

type Assert<T extends true> = T;
type AssistantMessageProps = ComponentProps<typeof AssistantMessage>;

type _AssistantMessageUsesAssistantMessage = Assert<
  AssistantMessageProps["message"] extends Message & { role: "assistant" }
    ? true
    : false
>;
type _AssistantMessageAcceptsAssistantMessage = Assert<
  (Message & { role: "assistant" }) extends AssistantMessageProps["message"]
    ? true
    : false
>;
type _AssistantMessageRejectsUndefined = Assert<
  undefined extends AssistantMessageProps["message"] ? false : true
>;
type _AssistantMessageRejectsUserMessage = Assert<
  (Message & { role: "user" }) extends AssistantMessageProps["message"]
    ? false
    : true
>;
type _AssistantMessageRejectsSystemMessage = Assert<
  (Message & { role: "system" }) extends AssistantMessageProps["message"]
    ? false
    : true
>;
