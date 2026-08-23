import {
  listLlmTaskSelections as listLlmTaskSelectionsRequest,
  updateLlmTaskAuthority as updateLlmTaskAuthorityRequest,
  updateLlmTaskSelection as updateLlmTaskSelectionRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  TaskSelectionRead,
  TaskAuthorityUpdate,
  TaskSelectionUpdate,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type LlmTaskKind =
  "agent_chat" | "statement_extraction" | "subagent_default";

export type { TaskAuthorityUpdate, TaskSelectionRead, TaskSelectionUpdate };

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

export function updateLlmTaskAuthority(
  apiUrl: string,
  taskKind: LlmTaskKind,
  body: TaskAuthorityUpdate,
): Promise<TaskSelectionRead> {
  return updateLlmTaskAuthorityRequest({
    body,
    client: backendClient(apiUrl),
    path: { task_kind: taskKind },
  });
}
