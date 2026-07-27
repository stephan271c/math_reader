import { useMemo } from "react";

import {
  buildAssistantCitationProjection,
  buildStreamingAssistantCitationProjection,
  type AssistantCitationProjection,
} from "@/sections/chat/citations/projection";
import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import type { AssistantChatMessage } from "@/lib/chat/types";

const emptyStatementCitationTargetsByDocument: Record<
  string,
  StatementCitationTarget[]
> = {};

export function useAssistantCitations(
  message: AssistantChatMessage,
  statementCitationTargetsByDocument: Record<
    string,
    StatementCitationTarget[]
  > = emptyStatementCitationTargetsByDocument,
  isRunning = false,
): AssistantCitationProjection {
  return useMemo(
    () =>
      isRunning
        ? buildStreamingAssistantCitationProjection(message)
        : buildAssistantCitationProjection(
            message,
            statementCitationTargetsByDocument,
          ),
    [isRunning, message, statementCitationTargetsByDocument],
  );
}
