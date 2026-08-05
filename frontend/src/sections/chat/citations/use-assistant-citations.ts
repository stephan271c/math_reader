import { useMemo } from "react";

import {
  buildAssistantCitationProjection,
  buildStreamingAssistantCitationProjection,
  type AssistantCitationProjection,
} from "@/sections/chat/citations/projection";
import type { AssistantChatMessage } from "@/lib/chat/types";

export function useAssistantCitations(
  message: AssistantChatMessage,
  isRunning = false,
): AssistantCitationProjection {
  const isIncompleteStatementProjection =
    Boolean(message.metadata?.citation_context?.current_pdf_document_id) &&
    !message.parts.some(
      (part) => part.type === "data-statement-mention-annotations",
    );
  return useMemo(
    () =>
      isRunning || isIncompleteStatementProjection
        ? buildStreamingAssistantCitationProjection(message)
        : buildAssistantCitationProjection(message),
    [isIncompleteStatementProjection, isRunning, message],
  );
}
