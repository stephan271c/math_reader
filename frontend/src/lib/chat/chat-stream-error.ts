import type { UIMessageChunk } from "ai";

export const PUBLIC_CHAT_STREAM_ERROR = "The assistant response failed.";

const CHAT_STREAM_ERROR_KIND = "chat_stream_error";
const RESUMABLE_CHAT_STREAM_ID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

declare const resumableChatStreamIdBrand: unique symbol;
export type ResumableChatStreamId = string & {
  readonly [resumableChatStreamIdBrand]: true;
};

export function parseResumableChatStreamId(
  value: unknown,
): ResumableChatStreamId | null {
  return typeof value === "string" &&
    RESUMABLE_CHAT_STREAM_ID_PATTERN.test(value)
    ? (value as ResumableChatStreamId)
    : null;
}

export type ChatStreamErrorValue = Readonly<{
  kind: typeof CHAT_STREAM_ERROR_KIND;
  message: typeof PUBLIC_CHAT_STREAM_ERROR;
  streamId: ResumableChatStreamId;
}>;

export class ChatStreamError extends Error {
  readonly value: ChatStreamErrorValue;

  constructor(streamId: ResumableChatStreamId) {
    const value = Object.freeze({
      kind: CHAT_STREAM_ERROR_KIND,
      message: PUBLIC_CHAT_STREAM_ERROR,
      streamId,
    }) satisfies ChatStreamErrorValue;
    super(value.message);
    this.name = "ChatStreamError";
    this.value = value;

    // @assistant-ui/react-ai-sdk currently projects `Error.message` into the
    // assistant message status. Its core accepts JSON error values, so retain
    // this bounded shape at that one adapter boundary without message metadata
    // or a parallel failure registry.
    Object.defineProperty(this, "message", {
      configurable: false,
      enumerable: false,
      value,
      writable: false,
    });
  }
}

export function chatStreamErrorValue(
  value: unknown,
): ChatStreamErrorValue | null {
  const errorValue = value instanceof ChatStreamError ? value.value : value;
  if (!errorValue || typeof errorValue !== "object") return null;
  const candidate = errorValue as {
    kind?: unknown;
    message?: unknown;
    streamId?: unknown;
  };
  const streamId = parseResumableChatStreamId(candidate.streamId);
  if (
    candidate.kind !== CHAT_STREAM_ERROR_KIND ||
    candidate.message !== PUBLIC_CHAT_STREAM_ERROR ||
    !streamId
  ) {
    return null;
  }
  return {
    kind: CHAT_STREAM_ERROR_KIND,
    message: PUBLIC_CHAT_STREAM_ERROR,
    streamId,
  };
}

export function attachChatStreamFailure(
  stream: ReadableStream<UIMessageChunk>,
  streamId: ResumableChatStreamId | null,
  onError: (error: ChatStreamError) => void,
): ReadableStream<UIMessageChunk> {
  if (!streamId) return stream;
  return stream.pipeThrough(
    new TransformStream<UIMessageChunk, UIMessageChunk>({
      transform(chunk, controller) {
        if (
          chunk.type !== "error" ||
          chunk.errorText !== PUBLIC_CHAT_STREAM_ERROR
        ) {
          controller.enqueue(chunk);
          return;
        }
        const error = new ChatStreamError(streamId);
        try {
          onError(error);
        } catch {
          // Browser logging is best effort and cannot replace stream failure.
        }
        controller.error(error);
      },
    }),
  );
}
