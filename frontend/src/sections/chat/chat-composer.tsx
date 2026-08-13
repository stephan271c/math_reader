"use client";

import { ComposerPrimitive, useAuiState } from "@assistant-ui/react";
import {
  Check,
  ChevronDown,
  LoaderCircle,
  RefreshCw,
  Search,
} from "lucide-react";
import { useId, useMemo, useState, type Ref } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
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
import type { ChatModelSelection } from "@/sections/chat/runtime/chat-model-selection";
import { openLanguageModelSettings } from "@/sections/navigation/language-model-settings-event";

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
    presentation.modelSelection.isLoading ||
    presentation.modelSelection.error ||
    !presentation.modelSelection.selected?.available ||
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
          <ChatModelPicker selection={presentation.modelSelection} />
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

export function ChatModelPicker({
  selection,
}: {
  selection: ChatModelSelection;
}) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  const grouped = useMemo(() => {
    const query = search.trim().toLocaleLowerCase();
    const groups = new Map<string, typeof selection.options>();
    for (const option of selection.options) {
      const searchable =
        `${option.modelName} ${option.providerName} ${option.credentialLabel}`.toLocaleLowerCase();
      if (query && !searchable.includes(query)) continue;
      const groupKey = `${option.providerName}\u0000${option.credentialLabel}`;
      groups.set(groupKey, [...(groups.get(groupKey) ?? []), option]);
    }
    return [...groups.entries()];
  }, [search, selection.options]);
  const disabled = selection.isLoading || selection.isLocked;
  const label = selection.isLoading
    ? "Loading models…"
    : (selection.selected?.modelName ?? "Choose model");

  return (
    <div className="relative min-w-0">
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-expanded={open}
        aria-haspopup="dialog"
        disabled={disabled}
        onClick={() => setOpen((current) => !current)}
        className="max-w-52 gap-1.5 px-2 text-muted-foreground"
      >
        <span className="truncate">{label}</span>
        <ChevronDown className="size-3.5 shrink-0" />
      </Button>
      {open ? (
        <div
          aria-label="Choose a chat model"
          className="absolute bottom-full left-0 z-50 mb-2 flex max-h-96 w-80 flex-col overflow-hidden rounded-xl border border-border bg-popover text-popover-foreground shadow-lg"
          role="dialog"
        >
          <div className="relative border-b p-2">
            <Search className="pointer-events-none absolute top-1/2 left-4 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              autoFocus
              aria-label="Search models"
              className="h-8 pl-8"
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search models…"
              value={search}
            />
          </div>
          <div className="min-h-0 overflow-y-auto p-1" role="listbox">
            {grouped.length ? (
              grouped.map(([groupKey, options]) => {
                const first = options[0];
                if (!first) return null;
                return (
                  <div key={groupKey} className="py-1">
                    <div className="flex items-center justify-between gap-2 px-2 py-1 text-xs font-medium text-muted-foreground">
                      <span className="truncate">
                        {first.providerName} · {first.credentialLabel}
                      </span>
                      {first.discoverySupported &&
                      first.providerId &&
                      first.credentialId ? (
                        <button
                          type="button"
                          aria-label={`Refresh ${first.providerName} models`}
                          className="rounded p-1 hover:bg-muted disabled:opacity-50"
                          disabled={selection.isLocked}
                          onClick={() =>
                            void selection.refresh(
                              first.providerId as string,
                              first.credentialId as string,
                            )
                          }
                        >
                          <RefreshCw className="size-3.5" />
                        </button>
                      ) : null}
                    </div>
                    {options.map((option) => (
                      <button
                        key={option.key}
                        type="button"
                        aria-selected={selection.selected?.key === option.key}
                        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
                        disabled={!option.available || selection.isLocked}
                        onClick={() => {
                          selection.select(option.key);
                          setOpen(false);
                        }}
                        role="option"
                      >
                        <Check
                          className={`size-4 shrink-0 ${selection.selected?.key === option.key ? "opacity-100" : "opacity-0"}`}
                        />
                        <span className="min-w-0 flex-1 truncate">
                          {option.modelName}
                        </span>
                        {!option.available ? (
                          <span className="text-xs text-muted-foreground">
                            Unavailable
                          </span>
                        ) : null}
                      </button>
                    ))}
                  </div>
                );
              })
            ) : (
              <p className="px-3 py-5 text-center text-sm text-muted-foreground">
                No matching connected models.
              </p>
            )}
          </div>
          <button
            type="button"
            className="border-t px-3 py-2 text-left text-sm font-medium hover:bg-muted"
            onClick={() => {
              setOpen(false);
              openLanguageModelSettings();
            }}
          >
            Manage connections…
          </button>
        </div>
      ) : null}
    </div>
  );
}
