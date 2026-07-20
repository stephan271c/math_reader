"use client";

import { ComposerPrimitive, useAuiState } from "@assistant-ui/react";
import { LoaderCircle } from "lucide-react";
import { useId, type FormEvent, type Ref } from "react";

import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";

interface ChatComposerProps {
  hideToolCalls: boolean;
  isSubmissionBlocked?: boolean;
  showReasoning: boolean;
  textareaRef?: Ref<HTMLTextAreaElement>;
  onBeforeSubmit: (event: FormEvent<HTMLFormElement>) => void;
  onHideToolCallsChange: (value: boolean) => void;
  onShowReasoningChange: (value: boolean) => void;
}

export function ChatComposer({
  hideToolCalls,
  isSubmissionBlocked = false,
  showReasoning,
  textareaRef,
  onBeforeSubmit,
  onHideToolCallsChange,
  onShowReasoningChange,
}: ChatComposerProps) {
  const composerId = useId();
  const hideToolCallsId = `${composerId}-render-tool-calls`;
  const showReasoningId = `${composerId}-render-reasoning`;
  const isRunning = useAuiState((state) => state.thread.isRunning);

  return (
    <ComposerPrimitive.Root
      onSubmitCapture={onBeforeSubmit}
      className="w-full min-w-0 max-w-full rounded-3xl border border-slate-200 bg-slate-50 shadow-sm"
    >
      <div className="grid min-w-0 grid-rows-[1fr_auto] gap-2">
        <ComposerPrimitive.Input
          ref={textareaRef}
          placeholder="Ask about the open PDFs..."
          submitMode="enter"
          className="field-sizing-content w-full min-w-0 max-w-full resize-none border-none bg-transparent px-4 pt-4 pb-0 shadow-none outline-none"
        />

        <div className="flex flex-wrap items-center justify-between gap-3 px-3 pt-2 pb-3">
          <div className="flex min-w-0 items-center space-x-2">
            <Switch
              id={hideToolCallsId}
              checked={hideToolCalls}
              onCheckedChange={onHideToolCallsChange}
            />
            <Label htmlFor={hideToolCallsId} className="text-sm text-slate-600">
              Hide Steps
            </Label>
          </div>
          <div className="flex min-w-0 items-center space-x-2">
            <Switch
              id={showReasoningId}
              checked={showReasoning}
              onCheckedChange={onShowReasoningChange}
            />
            <Label htmlFor={showReasoningId} className="text-sm text-slate-600">
              Show Reasoning
            </Label>
          </div>

          {isRunning ? (
            <ComposerPrimitive.Cancel render={<Button type="button" />}>
              Stop
            </ComposerPrimitive.Cancel>
          ) : (
            <ComposerPrimitive.Send
              disabled={isSubmissionBlocked}
              render={<Button type="submit" />}
            >
              {isSubmissionBlocked ? (
                <LoaderCircle className="h-4 w-4 animate-spin" />
              ) : null}
              Send
            </ComposerPrimitive.Send>
          )}
        </div>
      </div>
    </ComposerPrimitive.Root>
  );
}
