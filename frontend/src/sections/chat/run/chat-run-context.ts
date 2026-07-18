"use client";

import { useCallback, useMemo } from "react";

import {
  buildRunContext,
  buildRunContextFromBackendSelections,
  type AgentSettingsInput,
  type PendingSelection,
} from "@/lib/chat/scope";
import type { ActiveSelectionRequest } from "@/lib/api-client/types.gen";
import { useSettingsStore } from "@/lib/settings-store";

interface UseChatRunContextOptions {
  projectId: string;
}

export function useChatRunContext(options: UseChatRunContextOptions) {
  const { projectId } = options;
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

  const buildRunContextForSelections = useCallback(
    (selections: readonly PendingSelection[]) => {
      return buildRunContext(projectId, selections, settingsPayload);
    },
    [projectId, settingsPayload],
  );

  const buildCurrentRunContext = useCallback(
    () => buildRunContextForSelections([]),
    [buildRunContextForSelections],
  );

  const buildRunContextForSelectionRequests = useCallback(
    (selections: readonly ActiveSelectionRequest[]) => {
      return buildRunContextFromBackendSelections(
        projectId,
        selections,
        settingsPayload,
      );
    },
    [projectId, settingsPayload],
  );

  return {
    buildCurrentRunContext,
    buildRunContextForSelections,
    buildRunContextForSelectionRequests,
    settingsPayload,
  };
}
