import type { ComponentProps } from "react";
import type { Message } from "@/lib/chat-types";
import type { HumanMessage } from "./human";

type Assert<T extends true> = T;
type HumanMessageProps = ComponentProps<typeof HumanMessage>;

type _HumanMessageUsesHumanMessage = Assert<
  HumanMessageProps["message"] extends Message & { role: "user" }
    ? true
    : false
>;
type _HumanMessageAcceptsHumanMessage = Assert<
  (Message & { role: "user" }) extends HumanMessageProps["message"]
    ? true
    : false
>;
type _HumanMessageRejectsUndefined = Assert<
  undefined extends HumanMessageProps["message"] ? false : true
>;
type _HumanMessageRejectsAssistantMessage = Assert<
  (Message & { role: "assistant" }) extends HumanMessageProps["message"]
    ? false
    : true
>;
type _HumanMessageRejectsSystemMessage = Assert<
  (Message & { role: "system" }) extends HumanMessageProps["message"]
    ? false
    : true
>;
