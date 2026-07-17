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
import { useCurrentPdfContext } from "@/sections/pdf-viewer/pdf-current-context";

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
  const { getCurrentPdfContext } = useCurrentPdfContext();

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
      const { currentPdfName, currentPdfDocumentId, currentPdfPage } =
        getCurrentPdfContext();
      return buildRunContext(
        projectId,
        selections,
        currentPdfName,
        currentPdfDocumentId,
        settingsPayload,
        currentPdfPage,
      );
    },
    [getCurrentPdfContext, projectId, settingsPayload],
  );

  const buildCurrentRunContext = useCallback(
    () => buildRunContextForSelections([]),
    [buildRunContextForSelections],
  );

  const buildRunContextForSelectionRequests = useCallback(
    (selections: readonly ActiveSelectionRequest[]) => {
      const { currentPdfName, currentPdfDocumentId, currentPdfPage } =
        getCurrentPdfContext();
      return buildRunContextFromBackendSelections(
        projectId,
        selections,
        currentPdfName,
        currentPdfDocumentId,
        settingsPayload,
        currentPdfPage,
      );
    },
    [getCurrentPdfContext, projectId, settingsPayload],
  );

  return {
    buildCurrentRunContext,
    buildRunContextForSelections,
    buildRunContextForSelectionRequests,
    settingsPayload,
  };
}
