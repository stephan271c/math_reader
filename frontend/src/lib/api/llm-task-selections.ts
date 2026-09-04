import {
  deleteLlmTaskSelection as deleteLlmTaskSelectionRequest,
  listLlmTaskSelections as listLlmTaskSelectionsRequest,
  updateLlmTaskSelection as updateLlmTaskSelectionRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  LlmTaskKind,
  TaskSelectionRead,
  TaskSelectionUpdate,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type { LlmTaskKind, TaskSelectionRead, TaskSelectionUpdate };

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

export async function deleteLlmTaskSelection(
  apiUrl: string,
  taskKind: LlmTaskKind,
): Promise<void> {
  await deleteLlmTaskSelectionRequest({
    client: backendClient(apiUrl),
    path: { task_kind: taskKind },
  });
}
