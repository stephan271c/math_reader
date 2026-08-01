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
  return useMemo(
    () =>
      isRunning
        ? buildStreamingAssistantCitationProjection(message)
        : buildAssistantCitationProjection(message),
    [isRunning, message],
  );
}
