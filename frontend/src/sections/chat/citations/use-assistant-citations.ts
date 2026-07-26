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

export type AssistantCitationProjectors = Readonly<{
  settled: typeof buildAssistantCitationProjection;
  streaming: typeof buildStreamingAssistantCitationProjection;
}>;

const defaultProjectors: AssistantCitationProjectors = {
  settled: buildAssistantCitationProjection,
  streaming: buildStreamingAssistantCitationProjection,
};

export function useAssistantCitations(
  message: AssistantChatMessage,
  statementCitationTargetsByDocument: Record<
    string,
    StatementCitationTarget[]
  > = emptyStatementCitationTargetsByDocument,
  isRunning = false,
  projectors: AssistantCitationProjectors = defaultProjectors,
): AssistantCitationProjection {
  return useMemo(
    () =>
      isRunning
        ? projectors.streaming(message)
        : projectors.settled(message, statementCitationTargetsByDocument),
    [isRunning, message, projectors, statementCitationTargetsByDocument],
  );
}
