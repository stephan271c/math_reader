import {
  buildHumanMessage,
  buildSubmitPayload,
  type ChatRunContext,
  type PendingSelection,
} from "@/lib/chat-scope";
import type {
  SubmitOptions,
  SubmitPayload,
} from "@/providers/stream-contracts";

const MISSING_PROJECT_MESSAGE = "Select a project before starting a chat.";

export function submitChatPanelDraft(options: {
  buildRunContextForSelection: (
    selection: PendingSelection | null,
  ) => ChatRunContext;
  clearDocumentHighlights: (documentId: string) => void;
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

  const newHumanMessage = buildHumanMessage(
    options.createMessageId(),
    options.input,
    options.pendingSelection,
  );
  const context = options.buildRunContextForSelection(options.pendingSelection);

  options.setActiveRunHumanMessageId(newHumanMessage.id ?? null);
  options.setAssistantTextReceived(false);

  options.submit(buildSubmitPayload([newHumanMessage]), {
    context,
    optimisticValues: (prev) => ({
      messages: [...prev.messages, newHumanMessage],
    }),
  });

  options.setInput("");
  if (options.pendingSelection) {
    options.clearDocumentHighlights(options.pendingSelection.document_id);
  }
  options.setPendingSelection(null);
}
