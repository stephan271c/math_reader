import type { ComponentProps } from "react";
import type { Message } from "@/lib/chat-types";
import type { AssistantMessage } from "./ai";

type Assert<T extends true> = T;
type AssistantMessageProps = ComponentProps<typeof AssistantMessage>;

type _AssistantMessageUsesMessage = Assert<
  AssistantMessageProps["message"] extends Message ? true : false
>;
type _AssistantMessageRejectsUndefined = Assert<
  undefined extends AssistantMessageProps["message"] ? false : true
>;
