import type { MessageFormatRepository } from "@assistant-ui/react";

import type {
  ActiveSelectionRequest,
  ChatStreamRequest,
  ChatThreadWorkspaceStateUpdate,
} from "@/lib/api-client/types.gen";
import type { AgentReasoningEffort } from "@/lib/chat/scope";
import type { PdfChatMessage } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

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

type AgentRuntimeOverrides = Readonly<{
  agentModel?: string;
  agentApiKey?: string;
  agentProvider?: string;
  agentBaseUrl?: string;
  agentReasoningEffort?: AgentReasoningEffort;
}>;

export type MathReaderRunContext = Readonly<{
  localSubmissionId?: string;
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
      localSubmissionId?: string;
      text: string;
      selections: ActiveSelectionRequest[];
      settings: AgentSettingsInput;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "edit";
      text: string;
      settings: AgentSettingsInput;
      targetMessageId: string;
      workspaceState: ChatThreadWorkspaceStateUpdate;
    }>
  | Readonly<{
      kind: "regenerate";
      settings: AgentSettingsInput;
      targetMessageId: string;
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
}: StreamRequestPreparation): {
  api: string;
  body: ChatStreamRequest;
} {
  const api = `${apiUrl}/api/v1/chat/threads/${canonicalThreadId}/stream`;
  const settings = normalizedAgentSettings(action.settings);
  switch (action.kind) {
    case "submit":
      return {
        api,
        body: {
          command: "submit",
          text: action.text,
          selections: action.selections,
          workspaceState: action.workspaceState,
          ...settings,
        },
      };
    case "edit":
      return {
        api,
        body: {
          command: "edit",
          targetMessageId: action.targetMessageId,
          text: action.text,
          workspaceState: action.workspaceState,
          ...settings,
        },
      };
    case "regenerate":
      return {
        api,
        body: {
          command: "regenerate",
          targetMessageId: action.targetMessageId,
          ...settings,
        },
      };
  }
}

function normalizedAgentSettings(
  settings: AgentSettingsInput,
): AgentRuntimeOverrides {
  const normalized: {
    agentModel?: string;
    agentApiKey?: string;
    agentProvider?: string;
    agentBaseUrl?: string;
    agentReasoningEffort?: AgentReasoningEffort;
  } = {};
  for (const key of [
    "agentModel",
    "agentApiKey",
    "agentProvider",
    "agentBaseUrl",
  ] as const) {
    const value = settings[key]?.trim();
    if (value) normalized[key] = value;
  }
  if (settings.agentReasoningEffort !== undefined) {
    normalized.agentReasoningEffort = settings.agentReasoningEffort;
  }
  return normalized;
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
      settings: fallbackSettings,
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
      text,
      settings: runContext.settings,
      targetMessageId,
      workspaceState: runContext.workspaceState,
    };
  }
  return {
    kind: "submit",
    localSubmissionId:
      runContext.localSubmissionId ?? submitted.metadata?.local_submission_id,
    text,
    selections: runContext.selections,
    settings: runContext.settings,
    workspaceState: runContext.workspaceState,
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
