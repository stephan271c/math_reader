import { buildHumanMessage, type PendingSelection } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";

export type PreparedChatPanelDraftSubmit =
  | { kind: "ignored" }
  | { kind: "missing-project" }
  | { kind: "ready"; message: Message };

export function prepareChatPanelDraftSubmit(options: {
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

  return {
    kind: "ready",
    message: buildHumanMessage(
      options.createMessageId(),
      options.input,
      options.pendingSelection,
    ),
  };
}
