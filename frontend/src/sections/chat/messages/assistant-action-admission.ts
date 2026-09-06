import { toast } from "sonner";
import type { CreateAttachment } from "@assistant-ui/react";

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

/** Application context is a real attachment even when the edit has no main text. */
export async function submitRuntimeAttachmentOnlyEdit<RunConfig>(
  composer: Readonly<{
    addAttachment: (attachment: CreateAttachment) => Promise<void>;
    getState: () => { attachments: readonly { id: string }[] };
    send: () => void;
    setRunConfig: (runConfig: RunConfig) => void;
    setText: (text: string) => void;
  }>,
  submission: Readonly<{
    runConfig: RunConfig;
    attachments: readonly CreateAttachment[];
  }>,
): Promise<boolean> {
  try {
    const existing = new Set(
      composer.getState().attachments.map((attachment) => attachment.id),
    );
    // Complete snapshot attachments are admitted synchronously by the native
    // composer. Batch their additions before yielding, then send through its
    // normal edit path so explicit null-parent ancestry remains intact.
    await Promise.all(
      submission.attachments
        .filter((attachment) => !attachment.id || !existing.has(attachment.id))
        .map((attachment) => composer.addAttachment(attachment)),
    );
    return submitRuntimeUserEdit(composer, {
      text: "",
      runConfig: submission.runConfig,
    });
  } catch (error) {
    logApiError("Failed to prepare edited chat context", error);
    toast.error("Unable to submit this edit.", {
      description: "Please try again.",
    });
    return false;
  }
}
