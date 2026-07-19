"use client";

import { useCallback, useMemo } from "react";

import {
  buildRunContextFromBackendSelections,
  type AgentSettingsInput,
} from "@/lib/chat/scope";
import type { ActiveSelectionRequest } from "@/lib/api-client/types.gen";
import { useSettingsStore } from "@/lib/settings-store";

export function useChatRunContext() {
  const {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
  } = useSettingsStore();

  const settingsPayload = useMemo<AgentSettingsInput>(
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

  const buildCurrentRunContext = useCallback(
    () => buildRunContextFromBackendSelections([], settingsPayload),
    [settingsPayload],
  );

  const buildRunContextForSelectionRequests = useCallback(
    (selections: readonly ActiveSelectionRequest[]) => {
      return buildRunContextFromBackendSelections(selections, settingsPayload);
    },
    [settingsPayload],
  );

  return {
    buildCurrentRunContext,
    buildRunContextForSelectionRequests,
    settingsPayload,
  };
}
