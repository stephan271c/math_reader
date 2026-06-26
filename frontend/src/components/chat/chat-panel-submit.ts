import {
  backendSelectionForChat,
  buildHumanMessage,
  type ChatRunContext,
  highlightTargetForPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import type {
  SubmitOptions,
  SubmitPayload,
} from "@/providers/stream-contracts";
import type { ClearDocumentHighlightsTarget } from "@/providers/pdf-viewer/types";

const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

export function submitChatPanelDraft(options: {
  buildRunContextForSelection: (
    selection: PendingSelection | null,
  ) => ChatRunContext;
  clearDocumentHighlights: (target: ClearDocumentHighlightsTarget) => void;
  createMessageId: () => string;
  input: string;
  isLoading: boolean;
  pendingSelection: PendingSelection | null;
  projectId: string;
  setActiveRunHumanMessageId: (messageId: string | null) => void;
  setAssistantTextReceived: (received: boolean) => void;
  setInput: (value: string) => void;
  setPendingSelection: (selection: PendingSelection | null) => void;
  showMissingProjectToast: (message: string) => void;
  submit: (payload: SubmitPayload, options: SubmitOptions) => void;
}): void {
  if (!options.input.trim() || options.isLoading) {
    return;
  }

  if (!options.projectId) {
    options.showMissingProjectToast(MISSING_PROJECT_MESSAGE);
    return;
  }

  const humanMessageId = options.createMessageId();
  const newHumanMessage = buildHumanMessage(
    humanMessageId,
    options.input,
    backendSelectionForChat(options.pendingSelection),
  );
  const context = options.buildRunContextForSelection(options.pendingSelection);

  options.setActiveRunHumanMessageId(humanMessageId);
  options.setAssistantTextReceived(false);

  const payload: SubmitPayload = { messages: [newHumanMessage] };

  options.submit(payload, {
    context,
    optimisticValues: (prev) => ({
      messages: [...prev.messages, newHumanMessage],
    }),
  });

  options.setInput("");
  if (options.pendingSelection) {
    options.clearDocumentHighlights(
      highlightTargetForPendingSelection(options.pendingSelection),
    );
  }
  options.setPendingSelection(null);
}
