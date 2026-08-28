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

export function submitRuntimeUserEdit<RunConfig>(
  composer: Readonly<{
    send: () => void;
    setRunConfig: (runConfig: RunConfig) => void;
    setText: (text: string) => void;
  }>,
  submission: Readonly<{ runConfig: RunConfig; text: string }>,
): boolean {
  try {
    composer.setText(submission.text);
    composer.setRunConfig(submission.runConfig);
    composer.send();
    return true;
  } catch (error) {
    logApiError("Failed to admit edited chat message", error);
    toast.error("Unable to submit this edit.", {
      description: "Please try again.",
    });
    return false;
  }
}
