import type { MessageFormatRepository } from "@assistant-ui/react";

import type {
  ActiveSelectionRequest,
  ChatStreamRequest,
  PdfChatSubmittedMessageRequest,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";
import type { AgentReasoningEffort } from "@/lib/chat/scope";
import type { PdfChatMessage } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatAnchorMutationScope } from "@/lib/chat/threads/anchor-cache";

export interface AgentSettingsInput {
  agentModel?: string | null;
  agentApiKey?: string | null;
  agentProvider?: string | null;
  agentBaseUrl?: string | null;
  agentReasoningEffort?: AgentReasoningEffort;
}

export type MathReaderRunContext = Readonly<{
  settings: AgentSettingsInput;
  selections: ActiveSelectionRequest[];
  workspaceState: ChatThreadWorkspaceStateUpdate;
}>;

export type MathReaderRegenerationContext = Readonly<{
  targetMessageId: string;
}>;

export type MathReaderStreamAction =
  | Readonly<{
      kind: "submit";
      message: PdfChatSubmittedMessageRequest;
      selections: ActiveSelectionRequest[];
      settings: AgentSettingsInput;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "edit";
      message: PdfChatSubmittedMessageRequest;
      settings: AgentSettingsInput;
      targetMessageId: string;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "regenerate";
      settings: AgentSettingsInput;
      targetMessageId: string;
    }>;

export type CanonicalHistoryTailCursor = Readonly<{
  fromMessageId: string;
  requireExistingMessage: boolean;
}>;

type StreamRequestPreparation = Readonly<{
  action: MathReaderStreamAction;
  apiUrl: string;
  canonicalThreadId: CanonicalThreadId;
}>;

type StreamActionPreparation = Readonly<{
  fallbackSettings: AgentSettingsInput;
  messages: PdfChatMessage[];
  requestMetadata: unknown;
  trigger: "submit-message" | "regenerate-message";
}>;

const CHAT_TRANSPORT_ERROR_FALLBACK = "The assistant request failed.";

export async function sanitizeChatTransportResponse(
  response: Response,
): Promise<Response> {
  if (response.ok) return response;

  let publicMessage = CHAT_TRANSPORT_ERROR_FALLBACK;
  try {
    const payload: unknown = await response.clone().json();
    if (payload && typeof payload === "object" && "error" in payload) {
      const error = (payload as { error?: unknown }).error;
      if (error && typeof error === "object" && "message" in error) {
        const message = (error as { message?: unknown }).message;
        if (typeof message === "string" && message.trim()) {
          publicMessage = message.trim();
        }
      }
    }
  } catch {
    // Malformed and non-application responses share one bounded public fallback.
  }

  const headers = new Headers(response.headers);
  headers.delete("content-encoding");
  headers.delete("content-length");
  headers.delete("transfer-encoding");
  headers.set("content-type", "text/plain; charset=utf-8");
  return new Response(publicMessage, {
    headers,
    status: response.status,
    statusText: response.statusText,
  });
}

export function prepareMathReaderStreamRequest({
  action,
  apiUrl,
  canonicalThreadId,
}: StreamRequestPreparation): { api: string; body: ChatStreamRequest } {
  const api = `${apiUrl}/api/v1/chat/threads/${canonicalThreadId}/stream`;
  switch (action.kind) {
    case "submit":
      return {
        api,
        body: {
          id: canonicalThreadId,
          trigger: "submit-message",
          message: action.message,
          selections: action.selections,
          workspaceState: action.workspaceState,
          ...action.settings,
        },
      };
    case "edit":
      return {
        api,
        body: {
          id: canonicalThreadId,
          trigger: "submit-message",
          message: action.message,
          action: {
            type: "edit",
            targetMessageId: action.targetMessageId,
          },
          workspaceState: action.workspaceState,
          ...action.settings,
        },
      };
    case "regenerate":
      return {
        api,
        body: {
          id: canonicalThreadId,
          trigger: "regenerate-message",
          messageId: action.targetMessageId,
          ...action.settings,
        },
      };
  }
}

export function buildMathReaderStreamAction({
  fallbackSettings,
  messages,
  requestMetadata,
  trigger,
}: StreamActionPreparation): MathReaderStreamAction {
  if (trigger === "regenerate-message") {
    const regenerationContext = mathReaderRegenerationContext(requestMetadata);
    if (!regenerationContext?.targetMessageId.trim()) {
      throw new Error("Chat regeneration target is missing.");
    }
    return {
      kind: "regenerate",
      settings: fallbackSettings,
      targetMessageId: regenerationContext.targetMessageId,
    };
  }

  const runContext = mathReaderRunContext(requestMetadata);
  const submitted = messages.at(-1);
  if (
    !submitted ||
    submitted.role !== "user" ||
    !submitted.id.trim() ||
    !runContext
  ) {
    throw new Error("Chat submission context is missing.");
  }
  const message = {
    id: submitted.id,
    role: "user" as const,
    parts: submitted.parts
      .filter((part) => part.type === "text")
      .map((part) => ({ type: "text" as const, text: part.text })),
  };
  const targetMessageId = submitted.metadata?.edit_target_message_id;
  if (targetMessageId !== undefined) {
    if (!targetMessageId.trim()) {
      throw new Error("Chat edit target is missing.");
    }
    return {
      kind: "edit",
      message: { ...message, id: targetMessageId },
      settings: runContext.settings,
      targetMessageId,
      workspaceState: runContext.workspaceState,
    };
  }
  return {
    kind: "submit",
    message,
    selections: runContext.selections,
    settings: runContext.settings,
    workspaceState: runContext.workspaceState,
  };
}

export function canonicalHistoryTailCursor(
  action: MathReaderStreamAction,
  messages: readonly PdfChatMessage[],
): CanonicalHistoryTailCursor {
  if (action.kind === "submit") {
    return {
      fromMessageId: action.message.id,
      requireExistingMessage: false,
    };
  }
  if (action.kind === "edit") {
    return {
      fromMessageId: action.targetMessageId,
      requireExistingMessage: true,
    };
  }

  const parent = messages.findLast((message) => message.role === "user");
  const parentId =
    parent?.metadata?.backend_message_id?.trim() || parent?.id.trim();
  if (!parentId) {
    throw new Error("Chat regeneration parent is missing.");
  }
  return { fromMessageId: parentId, requireExistingMessage: true };
}

export function chatAnchorMutationScope(
  action: MathReaderStreamAction,
): ChatAnchorMutationScope {
  if (action.kind !== "submit") {
    return { documentIds: [], kind: "exact" };
  }
  return {
    documentIds: [
      ...new Set(action.selections.map(({ document_id }) => document_id)),
    ],
    kind: "exact",
  };
}

export function regenerationRunConfig(targetMessageId: string) {
  return {
    custom: {
      mathReaderRegeneration: { targetMessageId },
    },
  } satisfies {
    custom: { mathReaderRegeneration: MathReaderRegenerationContext };
  };
}

export function mathReaderRunContext(
  metadata: unknown,
): MathReaderRunContext | null {
  if (!metadata || typeof metadata !== "object") return null;
  const custom = (metadata as { custom?: unknown }).custom;
  if (!custom || typeof custom !== "object") return null;
  return (custom as { mathReader?: MathReaderRunContext }).mathReader ?? null;
}

function mathReaderRegenerationContext(
  metadata: unknown,
): MathReaderRegenerationContext | null {
  if (!metadata || typeof metadata !== "object") return null;
  const custom = (metadata as { custom?: unknown }).custom;
  if (!custom || typeof custom !== "object") return null;
  const context = (custom as { mathReaderRegeneration?: unknown })
    .mathReaderRegeneration;
  if (!context || typeof context !== "object") return null;
  const targetMessageId = (context as { targetMessageId?: unknown })
    .targetMessageId;
  return typeof targetMessageId === "string" ? { targetMessageId } : null;
}

export function canonicalMessageRepository(
  messages: PdfChatMessage[],
): MessageFormatRepository<PdfChatMessage> {
  let parentId: string | null = null;
  return {
    headId: messages.at(-1)?.id ?? null,
    messages: messages.map((message) => {
      const item = { parentId, message };
      parentId = message.id;
      return item;
    }),
  };
}
