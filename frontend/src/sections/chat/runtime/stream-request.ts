import type { MessageFormatRepository } from "@assistant-ui/react";

import type {
  ActiveSelectionRequest,
  ChatStreamRequest,
  ChatThreadWorkspaceStateUpdate,
  LlmRouteRefSchema,
} from "@/lib/api-client/types.gen";
import type { PdfChatMessage } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { AgentReasoningEffort } from "@/lib/chat/scope";

/** @deprecated Request compatibility only; values are never serialized. */
export interface AgentSettingsInput {
  agentModel?: string | null;
  agentApiKey?: string | null;
  agentProvider?: string | null;
  agentBaseUrl?: string | null;
  agentReasoningEffort?: AgentReasoningEffort;
}

export const CHAT_HUMAN_MESSAGE_MAX_LENGTH = 20_000;
// HTML maxLength counts UTF-16 code units. Keep that native backstop large
// enough for 20,000 non-BMP code points; the shared input limiter below
// enforces the actual API contract for every mix of Unicode characters.
export const CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH =
  CHAT_HUMAN_MESSAGE_MAX_LENGTH * 2;

export function chatHumanMessageCodePointLength(text: string): number {
  return Array.from(text).length;
}

export function isChatHumanMessageOverLimit(text: string): boolean {
  return chatHumanMessageCodePointLength(text) > CHAT_HUMAN_MESSAGE_MAX_LENGTH;
}

export type MathReaderRunContext = Readonly<{
  localSubmissionId?: string;
  modelRoute?: LlmRouteRefSchema | null;
  settings: AgentSettingsInput;
  selections: ActiveSelectionRequest[];
  workspaceState: ChatThreadWorkspaceStateUpdate;
}>;

export type MathReaderRegenerationContext = Readonly<{
  targetMessageId: string;
  modelRoute?: LlmRouteRefSchema | null;
  settings?: AgentSettingsInput;
}>;

export type MathReaderStreamAction =
  | Readonly<{
      kind: "submit";
      localSubmissionId?: string;
      modelRoute?: LlmRouteRefSchema | null;
      text: string;
      selections: ActiveSelectionRequest[];
      settings?: AgentSettingsInput;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "edit";
      modelRoute?: LlmRouteRefSchema | null;
      text: string;
      settings?: AgentSettingsInput;
      targetMessageId: string;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "regenerate";
      modelRoute?: LlmRouteRefSchema | null;
      settings?: AgentSettingsInput;
      targetMessageId: string;
    }>;

type StreamRequestPreparation = Readonly<{
  action: MathReaderStreamAction;
  apiUrl: string;
  canonicalThreadId: CanonicalThreadId;
}>;

type StreamActionPreparation = Readonly<{
  fallbackSettings?: AgentSettingsInput;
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
}: StreamRequestPreparation): {
  api: string;
  body: ChatStreamRequest;
} {
  const api = `${apiUrl}/api/v1/chat/threads/${canonicalThreadId}/stream`;
  switch (action.kind) {
    case "submit":
      return {
        api,
        body: {
          command: "submit",
          ...(action.modelRoute === undefined
            ? {}
            : { modelRoute: action.modelRoute }),
          text: action.text,
          selections: action.selections,
          workspaceState: action.workspaceState,
        },
      };
    case "edit":
      return {
        api,
        body: {
          command: "edit",
          ...(action.modelRoute === undefined
            ? {}
            : { modelRoute: action.modelRoute }),
          targetMessageId: action.targetMessageId,
          text: action.text,
          workspaceState: action.workspaceState,
        },
      };
    case "regenerate":
      return {
        api,
        body: {
          command: "regenerate",
          ...(action.modelRoute === undefined
            ? {}
            : { modelRoute: action.modelRoute }),
          targetMessageId: action.targetMessageId,
        },
      };
  }
}

function admittedHumanText(message: PdfChatMessage): string {
  const text = message.parts
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join("");
  if (!text.trim()) {
    throw new Error("Chat message text is blank.");
  }
  if (isChatHumanMessageOverLimit(text)) {
    throw new Error(
      `Chat message text exceeds ${CHAT_HUMAN_MESSAGE_MAX_LENGTH} characters.`,
    );
  }
  return text;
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
      modelRoute: regenerationContext.modelRoute,
      settings: regenerationContext.settings ?? fallbackSettings,
      targetMessageId: regenerationContext.targetMessageId,
    };
  }

  const runContext = mathReaderRunContext(requestMetadata);
  const submitted = messages.at(-1);
  if (!submitted || submitted.role !== "user" || !runContext) {
    throw new Error("Chat submission context is missing.");
  }
  const text = admittedHumanText(submitted);
  const targetMessageId = submitted.metadata?.edit_target_message_id;
  if (targetMessageId !== undefined) {
    if (!targetMessageId.trim()) {
      throw new Error("Chat edit target is missing.");
    }
    return {
      kind: "edit",
      modelRoute: runContext.modelRoute,
      settings: runContext.settings ?? fallbackSettings,
      text,
      targetMessageId,
      workspaceState: runContext.workspaceState,
    };
  }
  return {
    kind: "submit",
    modelRoute: runContext.modelRoute,
    settings: runContext.settings ?? fallbackSettings,
    localSubmissionId:
      runContext.localSubmissionId ?? submitted.metadata?.local_submission_id,
    text,
    selections: runContext.selections,
    workspaceState: runContext.workspaceState,
  };
}

export function regenerationRunConfig(
  targetMessageId: string,
  modelRoute?: LlmRouteRefSchema | null,
) {
  return {
    custom: {
      mathReaderRegeneration: { modelRoute, targetMessageId },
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
  if (typeof targetMessageId !== "string") return null;
  const modelRoute = (context as { modelRoute?: LlmRouteRefSchema | null })
    .modelRoute;
  return { modelRoute, targetMessageId };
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
