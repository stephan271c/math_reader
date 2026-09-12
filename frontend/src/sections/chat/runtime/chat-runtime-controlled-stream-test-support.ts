import { v4 as uuidv4 } from "uuid";
import type { PdfChatMessage } from "@/lib/chat/types";

type ChatDataPart = Extract<
  PdfChatMessage["parts"][number],
  { type: `data-${string}` }
>;

import {
  parseResumableChatStreamId,
  PUBLIC_CHAT_STREAM_ERROR,
  type ResumableChatStreamId,
} from "@/lib/chat/chat-stream-error";

export type ControlledStream = Readonly<{
  abort: () => void;
  disconnect: () => void;
  fail: () => void;
  finish: () => void;
  pushText: (text: string) => void;
  pushData: (part: ChatDataPart) => void;
  streamId: ResumableChatStreamId;
}>;

export function createControlledStream(
  streamKey: string,
  messageId: string,
  signal: AbortSignal,
  streams: Map<string, ControlledStream>,
  activeStreams: Set<ControlledStream>,
  onAbort: () => void,
  onFinish: (text: string) => void,
  options: Readonly<{ messageMetadata?: unknown; streamId?: string }> = {},
): Readonly<{ response: Response; stream: ControlledStream }> {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined;
  let settled = false;
  let accumulatedText = "";
  const textPartId = `text-${messageId}`;
  const streamId = parseResumableChatStreamId(options.streamId ?? uuidv4());
  if (!streamId) {
    throw new Error("Controlled stream ID must be a valid UUIDv4.");
  }
  const enqueue = (chunk: unknown) => {
    if (settled || !controller) return;
    controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));
  };
  const release = () => {
    signal.removeEventListener("abort", disconnect);
    activeStreams.delete(controlledStream);
    if (streams.get(streamKey) === controlledStream) streams.delete(streamKey);
  };
  const abort = () => {
    if (settled) return;
    settled = true;
    release();
    onAbort();
    controller?.error(
      new DOMException("The operation was aborted.", "AbortError"),
    );
  };
  const disconnect = () => {
    if (settled || !controller) return;
    const disposableReader = controller;
    controller = undefined;
    disposableReader.error(new TypeError("Synthetic response disconnect."));
  };
  const stream = new ReadableStream<Uint8Array>({
    start(nextController) {
      controller = nextController;
      enqueue({
        type: "start",
        messageId,
        ...(options.messageMetadata === undefined
          ? {}
          : { messageMetadata: options.messageMetadata }),
      });
      enqueue({ type: "text-start", id: textPartId });
    },
    cancel() {
      // Response readers are disposable. Cancelling one never selects the
      // modeled backend producer outcome.
      controller = undefined;
    },
  });
  const controlledStream: ControlledStream = {
    abort,
    disconnect,
    fail: () => {
      if (settled) return;
      enqueue({ type: "error", errorText: PUBLIC_CHAT_STREAM_ERROR });
      controller?.enqueue(encoder.encode("data: [DONE]\n\n"));
      settled = true;
      release();
      controller?.close();
    },
    finish: () => {
      if (settled) return;
      enqueue({ type: "text-end", id: textPartId });
      enqueue({ type: "finish", finishReason: "stop" });
      controller?.enqueue(encoder.encode("data: [DONE]\n\n"));
      settled = true;
      onFinish(accumulatedText);
      release();
      controller?.close();
    },
    pushText: (text) => {
      accumulatedText += text;
      enqueue({ type: "text-delta", id: textPartId, delta: text });
    },
    pushData: enqueue,
    streamId,
  };
  streams.set(streamKey, controlledStream);
  activeStreams.add(controlledStream);
  if (signal.aborted) disconnect();
  else signal.addEventListener("abort", disconnect, { once: true });
  return {
    response: new Response(stream, {
      headers: {
        "content-type": "text/event-stream",
        "x-resumable-stream-id": streamId,
        "x-vercel-ai-ui-message-stream": "v1",
      },
      status: 200,
    }),
    stream: controlledStream,
  };
}
