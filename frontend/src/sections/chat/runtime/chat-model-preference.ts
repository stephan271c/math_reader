import type { QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  updateLlmTaskSelection,
  type TaskSelectionUpdate,
} from "@/lib/api/llm-task-selections";
import { invalidateLlmCatalogsBestEffort } from "@/lib/chat/model-catalog-cache";
import { queryKeys } from "@/lib/query-keys";

// The browser workspace QueryClient survives project changes and runtime
// remounts. Its queue orders agent_chat saves within this app instance; other
// tabs and full page reloads are outside this ordering boundary.
const saveQueues = new WeakMap<QueryClient, Promise<void>>();

export function persistChatModelPreference(
  queryClient: QueryClient,
  apiUrl: string,
  selection: TaskSelectionUpdate,
): void {
  const capturedSelection = { ...selection };
  const pendingSave = (saveQueues.get(queryClient) ?? Promise.resolve())
    .then(async () => {
      await updateLlmTaskSelection(apiUrl, "agent_chat", capturedSelection);
      await invalidateLlmCatalogsBestEffort(queryClient, [
        queryKeys.llmTaskSelections(),
      ]);
    })
    .catch(() => {
      toast.error("Unable to save the chat model selection.");
    });
  saveQueues.set(queryClient, pendingSave);
}
