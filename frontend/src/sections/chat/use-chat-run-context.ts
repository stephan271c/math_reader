"use client";

import { useCallback, useMemo } from "react";

import {
  buildRunContext,
  type AgentSettingsInput,
  type PendingSelection,
} from "@/lib/chat-scope";
import { useSettingsStore } from "@/lib/settings-store";
import { usePdfViewerActions } from "@/providers/PdfViewer";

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
  const { getCurrentPdfContext } = usePdfViewerActions();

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

  const buildRunContextForSelection = useCallback(
    (selection: PendingSelection | null) => {
      const { currentPdfName, currentPdfDocumentId, currentPdfPage } =
        getCurrentPdfContext();
      return buildRunContext(
        projectId,
        selection,
        currentPdfName,
        currentPdfDocumentId,
        settingsPayload,
        currentPdfPage,
      );
    },
    [getCurrentPdfContext, projectId, settingsPayload],
  );

  const buildCurrentRunContext = useCallback(
    () => buildRunContextForSelection(null),
    [buildRunContextForSelection],
  );

  return {
    buildCurrentRunContext,
    buildRunContextForSelection,
    settingsPayload,
  };
}
