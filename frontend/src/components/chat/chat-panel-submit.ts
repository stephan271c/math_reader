import {
  buildHumanMessage,
  buildSubmitPayload,
  type ChatRunContext,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type {
  SubmitOptions,
  SubmitPayload,
} from "@/providers/stream-contracts";

export type PreparedChatPanelDraftSubmit =
  | { kind: "ignored" }
  | { kind: "missing-project" }
  | {
      kind: "ready";
      message: Message;
      beforeSubmit: {
        activeRunHumanMessageId: string | null;
        assistantTextReceived: false;
      };
      submit: {
        payload: SubmitPayload;
        options: SubmitOptions;
      };
      afterSubmit: {
        clearDraft: true;
        clearHighlightsDocumentId: string | null;
        clearPendingSelection: true;
      };
    };

export function prepareChatPanelDraftSubmit(options: {
  buildRunContextForSelection: (
    selection: PendingSelection | null,
  ) => ChatRunContext;
  createMessageId: () => string;
  input: string;
  isLoading: boolean;
  pendingSelection: PendingSelection | null;
  projectId: string;
}): PreparedChatPanelDraftSubmit {
  if (!options.input.trim() || options.isLoading) {
    return { kind: "ignored" };
  }

  if (!options.projectId) {
    return { kind: "missing-project" };
  }

  const newHumanMessage = buildHumanMessage(
    options.createMessageId(),
    options.input,
    options.pendingSelection,
  );
  const context = options.buildRunContextForSelection(options.pendingSelection);

  return {
    kind: "ready",
    message: newHumanMessage,
    beforeSubmit: {
      activeRunHumanMessageId: newHumanMessage.id ?? null,
      assistantTextReceived: false,
    },
    submit: {
      payload: buildSubmitPayload([newHumanMessage]),
      options: {
        context,
        optimisticValues: (prev) => ({
          messages: [...prev.messages, newHumanMessage],
        }),
      },
    },
    afterSubmit: {
      clearDraft: true,
      clearHighlightsDocumentId: options.pendingSelection?.document_id ?? null,
      clearPendingSelection: true,
    },
  };
}
