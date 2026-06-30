import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type { SubmitOptions, SubmitPayload } from "./chat-action-contracts";

declare const context: ChatRunContext;
declare const optionalMessages: { messages?: Message[] };
declare const record: Record<string, unknown>;
declare const submit: (payload: SubmitPayload, options: SubmitOptions) => void;

submit({ messages: [] }, { context });

// @ts-expect-error submit requires a concrete payload object.
submit(undefined, { context });

// @ts-expect-error submit requires a payload with concrete messages.
submit(record, { context });

// @ts-expect-error submit requires a payload with concrete messages.
submit({}, { context });

// @ts-expect-error submit requires messages, not optional messages.
submit(optionalMessages, { context });

// @ts-expect-error submit options require a concrete run context.
submit({ messages: [] }, {});

export {};
