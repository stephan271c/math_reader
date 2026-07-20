import type { MessageFormatRepository } from "@assistant-ui/react";

import type {
  ActiveSelectionRequest,
  ChatStreamRequest,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";
import type { AgentSettingsInput } from "@/lib/chat/scope";
import type { PdfChatMessage } from "@/lib/chat/types";

export type MathReaderRunContext = Readonly<{
  settings: AgentSettingsInput;
  selections: ActiveSelectionRequest[];
  workspaceState: ChatThreadWorkspaceStateUpdate;
}>;

export type MathReaderRegenerationContext = Readonly<{
  targetMessageId: string;
}>;

type StreamRequestPreparation = Readonly<{
  apiUrl: string;
  canonicalThreadId: string;
  fallbackSettings: AgentSettingsInput;
  messages: PdfChatMessage[];
  regenerationContext: MathReaderRegenerationContext | null;
  runContext: MathReaderRunContext | null;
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
  apiUrl,
  canonicalThreadId,
  fallbackSettings,
  messages,
  regenerationContext,
  runContext,
  trigger,
}: StreamRequestPreparation): { api: string; body: ChatStreamRequest } {
  if (!canonicalThreadId || canonicalThreadId.startsWith("__LOCALID_")) {
    throw new Error("Chat thread initialization did not settle.");
  }
  const settings = runContext?.settings ?? fallbackSettings;
  const api = `${apiUrl}/api/v1/chat/threads/${canonicalThreadId}/stream`;
  if (trigger === "regenerate-message") {
    const targetMessageId = regenerationContext?.targetMessageId;
    if (!targetMessageId) {
      throw new Error("Chat regeneration target is missing.");
    }
    return {
      api,
      body: {
        id: canonicalThreadId,
        trigger,
        messageId: targetMessageId,
        ...settings,
      },
    };
  }

  const submitted = messages.at(-1);
  if (!submitted || submitted.role !== "user" || !runContext) {
    throw new Error("Chat submission context is missing.");
  }
  return {
    api,
    body: {
      id: canonicalThreadId,
      trigger,
      message: {
        id: submitted.id,
        role: "user",
        parts: submitted.parts
          .filter((part) => part.type === "text")
          .map((part) => ({ type: "text" as const, text: part.text })),
      },
      ...(submitted.metadata?.edit_target_message_id
        ? {
            action: {
              type: "edit" as const,
              targetMessageId: submitted.metadata.edit_target_message_id,
            },
          }
        : {}),
      ...(submitted.metadata?.edit_target_message_id
        ? {}
        : { selections: runContext.selections }),
      workspaceState: runContext.workspaceState,
      ...settings,
    },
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
