import { useMemo } from "react";

import {
  buildAssistantCitationProjection,
  type AssistantCitationProjection,
  type CitationTarget,
} from "@/lib/chat-citations";
import type { AssistantChatMessage } from "@/lib/chat-types";

const emptyStatementCitationTargetsByDocument: Record<
  string,
  CitationTarget[]
> = {};

export function useAssistantCitations(
  message: AssistantChatMessage,
  statementCitationTargetsByDocument: Record<string, CitationTarget[]> =
    emptyStatementCitationTargetsByDocument,
): AssistantCitationProjection {
  return useMemo(
    () =>
      buildAssistantCitationProjection(
        message,
        statementCitationTargetsByDocument,
      ),
    [message, statementCitationTargetsByDocument],
  );
}
