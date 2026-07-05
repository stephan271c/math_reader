import type { DocumentChatAnchorCreate } from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";

export type SubmitAnchorPlan = {
  documentId: string;
  payload: Omit<DocumentChatAnchorCreate, "thread_id">;
};

export function createSubmitAnchorPlan(
  humanMessage: Message,
  context: ChatRunContext,
): SubmitAnchorPlan | null {
  const selection = context.selection;
  if (!selection || !humanMessage.id) {
    return null;
  }

  return {
    documentId: selection.document_id,
    payload: {
      message_id: humanMessage.id,
      pages: selection.pages,
      selected_text: selection.text,
      sentence_indices: selection.sentence_indices ?? null,
      source_offsets: selection.source_offsets ?? null,
    },
  };
}

export function createSubmittedAnchorPayload(
  submitAnchor: SubmitAnchorPlan,
  threadId: string,
): DocumentChatAnchorCreate {
  return {
    thread_id: threadId,
    ...submitAnchor.payload,
  };
}
