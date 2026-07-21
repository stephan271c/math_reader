import { toast } from "sonner";

import { logApiError } from "@/lib/frontend-logger";

export function canonicalAssistantRetryTarget(
  parentId: unknown,
  messages: readonly Readonly<{ id: string; role: string }>[],
): string | null {
  if (typeof parentId !== "string" || !parentId.trim()) return null;
  const parent = messages.find((candidate) => candidate.id === parentId);
  return parent?.role === "user" ? parentId : null;
}

export function appendRuntimeUserEdit<Message>(
  thread: Readonly<{ append: (message: Message) => void }>,
  message: Message,
): boolean {
  try {
    thread.append(message);
    return true;
  } catch (error) {
    logApiError("Failed to admit edited chat message", error);
    toast.error("Unable to submit this edit.", {
      description:
        error instanceof Error ? error.message : "Please try again.",
    });
    return false;
  }
}
