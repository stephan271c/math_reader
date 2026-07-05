import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type { ChatActions } from "./use-chat-actions";

declare const context: ChatRunContext;
declare const humanMessage: Message;
declare const optionalMessage: Message | undefined;
declare const record: Record<string, unknown>;
declare const submit: ChatActions["submit"];

submit(humanMessage, context);

// @ts-expect-error submit requires a concrete human message.
submit(undefined, context);

// @ts-expect-error submit requires a concrete human message, not an arbitrary record.
submit(record, context);

// @ts-expect-error submit requires a concrete human message, not an optional message.
submit(optionalMessage, context);

// @ts-expect-error submit no longer accepts the old message-array payload.
submit({ messages: [humanMessage] }, { context });

// @ts-expect-error submit requires a concrete run context as the second argument.
submit(humanMessage, {});

export {};
