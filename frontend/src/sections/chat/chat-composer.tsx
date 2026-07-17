"use client";

import { useId, type FormEvent, type Ref } from "react";
import { LoaderCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";

interface ChatComposerProps {
  canStop: boolean;
  hideToolCalls: boolean;
  input: string;
  isBusy: boolean;
  isSubmissionBlocked?: boolean;
  isStopPending: boolean;
  showReasoning: boolean;
  textareaRef?: Ref<HTMLTextAreaElement>;
  onCancel: () => void;
  onHideToolCallsChange: (value: boolean) => void;
  onInputChange: (value: string) => void;
  onShowReasoningChange: (value: boolean) => void;
  onSubmit: (event: FormEvent) => void;
}

export function ChatComposer({
  canStop,
  hideToolCalls,
  input,
  isBusy,
  isSubmissionBlocked = false,
  isStopPending,
  showReasoning,
  textareaRef,
  onCancel,
  onHideToolCallsChange,
  onInputChange,
  onShowReasoningChange,
  onSubmit,
}: ChatComposerProps) {
  const composerId = useId();
  const formId = `${composerId}-form`;
  const hideToolCallsId = `${composerId}-render-tool-calls`;
  const showReasoningId = `${composerId}-render-reasoning`;

  return (
    <div className="w-full min-w-0 max-w-full rounded-3xl border border-slate-200 bg-slate-50 shadow-sm">
      <div className="grid min-w-0 grid-rows-[1fr_auto] gap-2">
        <form id={formId} onSubmit={onSubmit}>
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            onKeyDown={(event) => {
              if (
                event.key === "Enter" &&
                !event.shiftKey &&
                !event.metaKey &&
                !event.nativeEvent.isComposing
              ) {
                event.preventDefault();
                const element = event.target as HTMLElement | undefined;
                element?.closest("form")?.requestSubmit();
              }
            }}
            placeholder="Ask about the open PDFs..."
            className="field-sizing-content w-full min-w-0 max-w-full resize-none border-none bg-transparent px-4 pt-4 pb-0 shadow-none outline-none"
          />
        </form>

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

          {canStop || isStopPending ? (
            <Button type="button" disabled={isStopPending} onClick={onCancel}>
              {isStopPending ? (
                <LoaderCircle className="h-4 w-4 animate-spin" />
              ) : null}
              {isStopPending ? "Requesting…" : "Stop"}
            </Button>
          ) : (
            <Button
              form={formId}
              type="submit"
              disabled={isBusy || isSubmissionBlocked || !input.trim()}
            >
              {isBusy ? (
                <LoaderCircle className="h-4 w-4 animate-spin" />
              ) : null}
              {isBusy ? "Sending…" : "Send"}
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
