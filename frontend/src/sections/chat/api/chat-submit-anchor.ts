import type { QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  createDocumentChatAnchor,
  type DocumentChatAnchorCreate,
  type DocumentChatAnchorRead,
} from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";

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

export function createAnchorForSubmit({
  apiUrl,
  isCurrentScope,
  queryClient,
  submitAnchor,
  threadId,
}: {
  apiUrl: string;
  isCurrentScope: () => boolean;
  queryClient: QueryClient;
  submitAnchor: SubmitAnchorPlan | null;
  threadId: string;
}): void {
  if (!submitAnchor) {
    return;
  }

  const anchorPayload: DocumentChatAnchorCreate = {
    thread_id: threadId,
    ...submitAnchor.payload,
  };

  createDocumentChatAnchor(apiUrl, submitAnchor.documentId, anchorPayload)
    .then((anchor) => {
      if (
        !isCurrentScope() ||
        anchor.document_id !== submitAnchor.documentId ||
        anchor.thread_id !== threadId
      ) {
        return;
      }
      queryClient.setQueryData<DocumentChatAnchorRead[]>(
        queryKeys.documentChatAnchors(apiUrl, submitAnchor.documentId),
        (anchors = []) => [
          anchor,
          ...anchors.filter((item) => item.id !== anchor.id),
        ],
      );
    })
    .catch((error) => {
      if (!isCurrentScope()) {
        return;
      }
      logApiError("Failed to create chat anchor", error);
      const message =
        error instanceof Error
          ? error.message
          : "Unable to create chat anchor.";
      toast.warning("Chat anchor was not saved", {
        description: message,
      });
    });
}
