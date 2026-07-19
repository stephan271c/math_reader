import { useMemo } from "react";

import {
  buildAssistantCitationProjection,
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
