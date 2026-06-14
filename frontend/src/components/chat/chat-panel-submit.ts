import {
  buildHumanMessage,
  buildSubmitPayload,
  type ChatRunContext,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type {
  StateType,
  SubmitOptions,
  SubmitPayload,
} from "@/providers/Stream";

interface SubmitChatPanelDraftOptions {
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
  setAssistantTextReceived: (value: boolean) => void;
  setInput: (value: string) => void;
  setPendingSelection: (selection: PendingSelection | null) => void;
  showNoActiveProjectError: () => void;
  submit: (payload: SubmitPayload, options: SubmitOptions) => void;
}

export function submitChatPanelDraft(
  options: SubmitChatPanelDraftOptions,
): boolean {
  if (!options.input.trim() || options.isLoading) {
    return false;
  }

  if (!options.projectId) {
    options.showNoActiveProjectError();
    return false;
  }

  options.setAssistantTextReceived(false);

  const newHumanMessage: Message = buildHumanMessage(
    options.createMessageId(),
    options.input,
    options.pendingSelection,
  );
  options.setActiveRunHumanMessageId(newHumanMessage.id ?? null);

  options.submit(buildSubmitPayload([newHumanMessage]), {
    context: options.buildRunContextForSelection(options.pendingSelection),
    optimisticValues: (prev: StateType) => ({
      messages: [...(prev.messages ?? []), newHumanMessage],
    }),
  });

  options.setInput("");
  if (options.pendingSelection) {
    options.clearDocumentHighlights(options.pendingSelection.document_id);
  }
  options.setPendingSelection(null);
  return true;
}
