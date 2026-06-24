"use client";

import { useCallback, useMemo } from "react";

import {
  buildRunContext,
  type AgentSettingsInput,
  type PendingSelection,
} from "@/lib/chat-scope";
import { documentCanSendToChatContext } from "@/lib/pdf-viewer-state";
import { useSettingsStore } from "@/lib/settings-store";
import { usePdfViewer } from "@/providers/PdfViewer";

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
  const { viewerState, currentPageByDocument, backendDocumentIdForViewerId } =
    usePdfViewer();

  const currentPdfName = viewerState.activeDocumentId
    ? (viewerState.documents[viewerState.activeDocumentId]?.name ?? null)
    : null;
  const activeViewerDocument = viewerState.activeDocumentId
    ? viewerState.documents[viewerState.activeDocumentId]
    : null;
  const currentPdfDocumentId =
    viewerState.activeDocumentId &&
    documentCanSendToChatContext(activeViewerDocument)
      ? backendDocumentIdForViewerId(viewerState.activeDocumentId)
      : null;
  const currentPdfPageNumber = viewerState.activeDocumentId
    ? (currentPageByDocument[viewerState.activeDocumentId] ?? null)
    : null;
  const currentPdfPage = useMemo(
    () =>
      currentPdfDocumentId && currentPdfPageNumber
        ? {
            document_id: currentPdfDocumentId,
            page_index: currentPdfPageNumber - 1,
            page_number: currentPdfPageNumber,
          }
        : null,
    [currentPdfDocumentId, currentPdfPageNumber],
  );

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
    (selection: PendingSelection | null) =>
      buildRunContext(
        projectId,
        selection,
        currentPdfName,
        currentPdfDocumentId,
        settingsPayload,
        currentPdfPage,
      ),
    [
      currentPdfDocumentId,
      currentPdfName,
      currentPdfPage,
      projectId,
      settingsPayload,
    ],
  );

  const buildCurrentRunContext = useCallback(
    () => buildRunContextForSelection(null),
    [buildRunContextForSelection],
  );

  return {
    backendDocumentId: currentPdfDocumentId,
    buildCurrentRunContext,
    buildRunContextForSelection,
    currentPdfName,
    currentPdfPage,
    settingsPayload,
  };
}
