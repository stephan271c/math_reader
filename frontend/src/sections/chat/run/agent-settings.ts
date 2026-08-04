"use client";

import { useSettingsStore } from "@/lib/settings-store";
import type { AgentSettingsInput } from "@/sections/chat/runtime/stream-request";

export function useAgentSettingsSnapshot(): AgentSettingsInput {
  const {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
  } = useSettingsStore();

  return {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
  };
}
