import type { ChatThreadRunChunkEventRead } from "@/lib/api-client/types.gen";
import type { AssistantChatMessage } from "@/lib/chat-types";

type StreamChunk = ChatThreadRunChunkEventRead["chunk"];
type MutablePart = Record<string, unknown>;

export function createEphemeralAssistant(
  assistantId: string,
): AssistantChatMessage {
  return {
    id: assistantId,
    role: "assistant",
    metadata: {},
    parts: [],
  };
}

export function applyEphemeralChunk(
  message: AssistantChatMessage,
  chunk: StreamChunk,
): AssistantChatMessage {
  switch (chunk.type) {
    case "start":
      if (chunk.messageId && chunk.messageId !== message.id) return message;
      return chunk.messageMetadata
        ? { ...message, metadata: chunk.messageMetadata }
        : message;
    case "message-metadata":
      return { ...message, metadata: chunk.messageMetadata };
    case "text-start":
      return appendPart(message, {
        type: "text",
        id: chunk.id,
        text: "",
        state: "streaming",
      });
    case "text-delta":
      return updatePart(message, chunk.id, "text", (part) => ({
        ...part,
        text: `${typeof part.text === "string" ? part.text : ""}${chunk.delta}`,
      }));
    case "text-end":
      return updatePart(message, chunk.id, "text", (part) => ({
        ...part,
        state: "done",
      }));
    case "reasoning-start":
      return appendPart(message, {
        type: "reasoning",
        id: chunk.id,
        text: "",
        state: "streaming",
      });
    case "reasoning-delta":
      return updatePart(message, chunk.id, "reasoning", (part) => ({
        ...part,
        text: `${typeof part.text === "string" ? part.text : ""}${chunk.delta}`,
      }));
    case "reasoning-end":
      return updatePart(message, chunk.id, "reasoning", (part) => ({
        ...part,
        state: "done",
      }));
    case "start-step":
      return appendPart(message, { type: "step-start" });
    case "tool-input-available":
      return appendPart(message, {
        type: `tool-${chunk.toolName}`,
        toolCallId: chunk.toolCallId,
        state: "input-available",
        input: chunk.input,
        title: chunk.title ?? undefined,
      });
    case "tool-output-available":
      return updateToolPart(message, chunk.toolCallId, (part) => ({
        ...part,
        state: "output-available",
        output: chunk.output,
      }));
    case "tool-output-error":
      return updateToolPart(message, chunk.toolCallId, (part) => ({
        ...part,
        state: "output-error",
        errorText: chunk.errorText,
      }));
    case "data-statement-search-source":
    case "data-rag-sources":
      return appendPart(message, {
        type: chunk.type,
        id: chunk.id ?? undefined,
        data: chunk.data,
        transient: chunk.transient ?? undefined,
      });
    case "finish-step":
    case "error":
    case "finish":
      return message;
  }
}

function appendPart(
  message: AssistantChatMessage,
  part: MutablePart,
): AssistantChatMessage {
  return {
    ...message,
    parts: [...message.parts, part] as AssistantChatMessage["parts"],
  };
}

function updatePart(
  message: AssistantChatMessage,
  id: string,
  type: "reasoning" | "text",
  update: (part: MutablePart) => MutablePart,
): AssistantChatMessage {
  const index = (message.parts as MutablePart[]).findIndex(
    (part) => part.type === type && part.id === id,
  );
  return updatePartAt(message, index, update);
}

function updateToolPart(
  message: AssistantChatMessage,
  toolCallId: string,
  update: (part: MutablePart) => MutablePart,
): AssistantChatMessage {
  const index = (message.parts as MutablePart[]).findIndex(
    (part) =>
      typeof part.type === "string" &&
      part.type.startsWith("tool-") &&
      part.toolCallId === toolCallId,
  );
  return updatePartAt(message, index, update);
}

function updatePartAt(
  message: AssistantChatMessage,
  index: number,
  update: (part: MutablePart) => MutablePart,
): AssistantChatMessage {
  if (index < 0) return message;
  const parts = [...(message.parts as MutablePart[])];
  parts[index] = update(parts[index]);
  return { ...message, parts: parts as AssistantChatMessage["parts"] };
}
