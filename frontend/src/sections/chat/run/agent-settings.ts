"use client";

import { useMemo } from "react";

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

  return useMemo(
    () => ({
      agentApiKey,
      agentModel,
      agentProvider,
      agentBaseUrl,
      agentReasoningEffort,
    }),
    [
      agentApiKey,
      agentBaseUrl,
      agentModel,
      agentProvider,
      agentReasoningEffort,
    ],
  );
}
