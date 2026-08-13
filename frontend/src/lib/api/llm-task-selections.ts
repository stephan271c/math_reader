import {
  listLlmTaskSelections as listLlmTaskSelectionsRequest,
  updateLlmTaskSelection as updateLlmTaskSelectionRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  TaskSelectionRead,
  TaskSelectionUpdate,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type LlmTaskKind =
  "agent_chat" | "statement_extraction" | "subagent_default";

export type { TaskSelectionRead, TaskSelectionUpdate };

export function listLlmTaskSelections(
  apiUrl: string,
): Promise<TaskSelectionRead[]> {
  return listLlmTaskSelectionsRequest({ client: backendClient(apiUrl) });
}

export function updateLlmTaskSelection(
  apiUrl: string,
  taskKind: LlmTaskKind,
  body: TaskSelectionUpdate,
): Promise<TaskSelectionRead> {
  return updateLlmTaskSelectionRequest({
    body,
    client: backendClient(apiUrl),
    path: { task_kind: taskKind },
  });
}
