import { useMemo } from "react";

import {
  buildAssistantCitationProjection,
  type AssistantCitationProjection,
} from "@/lib/chat-citation-projection";
import type { CitationTarget } from "@/lib/chat-citation-targets";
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
