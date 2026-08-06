"use client";

import { ComposerPrimitive, useAuiState } from "@assistant-ui/react";
import { LoaderCircle } from "lucide-react";
import { useId, useState, type Ref } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  useMathReaderChatRuntime,
  useMathReaderChatThreadPresentation,
} from "@/sections/chat/runtime/chat-runtime-provider";
import {
  CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH,
  isChatHumanMessageOverLimit,
} from "@/sections/chat/runtime/stream-request";
import type { WorkspaceCaptureReadiness } from "@/sections/chat/run/chat-surface-context";

interface ChatComposerProps {
  hideToolCalls: boolean;
  isSubmissionBlocked?: boolean;
  workspaceCaptureReadiness: WorkspaceCaptureReadiness;
  showReasoning: boolean;
  textareaRef?: Ref<HTMLTextAreaElement>;
  onBeforeSubmit: (event: { preventDefault: () => void }) => void;
  onHideToolCallsChange: (value: boolean) => void;
  onShowReasoningChange: (value: boolean) => void;
}

export function ChatComposer({
  hideToolCalls,
  isSubmissionBlocked = false,
  workspaceCaptureReadiness,
  showReasoning,
  textareaRef,
  onBeforeSubmit,
  onHideToolCallsChange,
  onShowReasoningChange,
}: ChatComposerProps) {
  const composerId = useId();
  const hideToolCallsId = `${composerId}-render-tool-calls`;
  const showReasoningId = `${composerId}-render-reasoning`;
  const parserIsRunning = useAuiState((state) => state.thread.isRunning);
  const composerText = useAuiState((state) => state.composer.text);
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const presentation = useMathReaderChatThreadPresentation(localThreadId);
  const isRunning = parserIsRunning || presentation.activity === "running";
  const { stopRun } = useMathReaderChatRuntime();
  const [isStopping, setIsStopping] = useState(false);
  const messageIsTooLong = isChatHumanMessageOverLimit(composerText);
  const submissionIsBlocked =
    isSubmissionBlocked ||
    messageIsTooLong ||
    workspaceCaptureReadiness !== "ready";
  const handleSubmitCapture = (
    event: React.SyntheticEvent<HTMLFormElement>,
  ) => {
    if (submissionIsBlocked) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    onBeforeSubmit(event);
  };

  const handleStop = async () => {
    if (isStopping) return;
    setIsStopping(true);
    try {
      if ((await stopRun(localThreadId)) === "unconfirmed") {
        toast.error("Unable to confirm Stop.", {
          description:
            "The assistant may still be running on the server. Canonical chat history was refreshed.",
        });
      }
    } catch {
      toast.error("Unable to confirm Stop.", {
        description:
          "The assistant may still be running on the server. Canonical chat history was refreshed.",
      });
    } finally {
      setIsStopping(false);
    }
  };

  // The chat runtime owns composer state; prevent browser restoration from
  // changing form controls before hydration, notably in Firefox.
  return (
    <ComposerPrimitive.Root
      autoComplete="off"
      onSubmit={handleSubmitCapture}
      className="w-full min-w-0 max-w-full rounded-3xl border border-border bg-muted shadow-sm"
    >
      <div className="grid min-w-0 grid-rows-[1fr_auto] gap-2">
        <ComposerPrimitive.Input
          ref={textareaRef}
          aria-invalid={messageIsTooLong}
          maxLength={CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH}
          placeholder="Ask about the open PDFs..."
          submitMode={submissionIsBlocked ? "none" : "enter"}
          className="field-sizing-content w-full min-w-0 max-w-full resize-none border-none bg-transparent px-4 pt-4 pb-0 shadow-none outline-none"
        />

        <div className="flex flex-wrap items-center justify-between gap-3 px-3 pt-2 pb-3">
          <div className="flex min-w-0 items-center space-x-2">
            <Switch
              id={hideToolCallsId}
              checked={hideToolCalls}
              onCheckedChange={onHideToolCallsChange}
            />
            <Label
              htmlFor={hideToolCallsId}
              className="text-sm text-muted-foreground"
            >
              Hide Steps
            </Label>
          </div>
          <div className="flex min-w-0 items-center space-x-2">
            <Switch
              id={showReasoningId}
              checked={showReasoning}
              onCheckedChange={onShowReasoningChange}
            />
            <Label
              htmlFor={showReasoningId}
              className="text-sm text-muted-foreground"
            >
              Show Reasoning
            </Label>
          </div>

          {isRunning ? (
            <Button
              type="button"
              aria-label="Stop"
              disabled={isStopping}
              onClick={() => void handleStop()}
            >
              {isStopping ? (
                <LoaderCircle className="h-4 w-4 animate-spin" />
              ) : null}
              Stop
            </Button>
          ) : (
            <div className="flex items-center gap-2">
              {messageIsTooLong ? (
                <span
                  aria-live="polite"
                  className="text-xs text-red-600 dark:text-red-400"
                >
                  Message must be 20,000 characters or fewer.
                </span>
              ) : null}
              {workspaceCaptureReadiness === "pending" ? (
                <span
                  aria-label="Preparing reader..."
                  aria-live="polite"
                  className="flex items-center gap-1.5 text-xs text-muted-foreground"
                  role="status"
                >
                  <LoaderCircle className="h-3.5 w-3.5 animate-spin" />
                  Preparing reader...
                </span>
              ) : null}
              <Button type="submit" disabled={submissionIsBlocked}>
                {isSubmissionBlocked ? (
                  <LoaderCircle className="h-4 w-4 animate-spin" />
                ) : null}
                Send
              </Button>
            </div>
          )}
        </div>
      </div>
    </ComposerPrimitive.Root>
  );
}
