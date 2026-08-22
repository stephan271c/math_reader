import {
  LITELLM_CHAT_PROVIDERS,
  type AgentProvider,
  type AgentReasoningEffort,
} from "@/lib/chat/scope";

const PROVIDER_VALUES = new Set<string>(["", ...LITELLM_CHAT_PROVIDERS]);

export const SETTINGS_REASONING_EFFORT_VALUES = [
  "",
  "default",
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
] as const satisfies readonly AgentReasoningEffort[];

const REASONING_VALUES = new Set<string>(SETTINGS_REASONING_EFFORT_VALUES);

export function parseSettingsProviderValue(
  value: string,
): AgentProvider | null {
  if (!PROVIDER_VALUES.has(value)) {
    return null;
  }

  return value as AgentProvider;
}

export function parseSettingsReasoningEffortValue(
  value: string,
): AgentReasoningEffort | null {
  if (!REASONING_VALUES.has(value)) {
    return null;
  }

  return value as AgentReasoningEffort;
}
