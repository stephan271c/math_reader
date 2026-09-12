"use client";

import { runThreadActionIfIdle } from "./thread-actions";

import {
  ComposerPrimitive,
  getExternalStoreMessages,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { Check, ListRestart, X } from "lucide-react";
import {
  createContext,
  use,
  useMemo,
  type ReactNode,
  type SubmitEvent,
} from "react";
import { toast } from "sonner";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { PdfChatMessage } from "@/lib/chat/types";
import { nativeEditContextAttachments } from "@/lib/chat/edit-attachments";
import { useHasPendingChatAnnotations } from "@/sections/chat/annotations/chat-annotations";
import { CitationPreviewPopoverProvider } from "@/sections/chat/citations/citation-preview-popover-provider";
import { useStatementCitationTargetHydration } from "@/sections/chat/citations/statement-citation-target-hydration";
import {
  AssistantMessage,
  AssistantMessageErrorFallback,
  AssistantMessageLoading,
} from "@/sections/chat/thread/messages/ai";
import { HumanMessage } from "@/sections/chat/thread/messages/human";
import { TooltipIconButton } from "@/sections/chat/thread/tooltip-icon-button";
import type { MathReaderRunContext } from "@/sections/chat/runtime/chat-runtime-provider";
import {
  useMathReaderChatRuntime,
  useMathReaderChatThreadPresentation,
} from "@/sections/chat/runtime/chat-runtime-provider";
import {
  CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH,
  isChatHumanMessageOverLimit,
  regenerationRunConfig,
} from "@/sections/chat/runtime/stream-request";
import {
  canonicalAssistantRetryTarget,
  submitRuntimeUserEdit,
  submitRuntimeAttachmentOnlyEdit,
} from "./assistant-action-admission";

type MessageListContextValue = Readonly<{
  assistantRendering: Readonly<{
    apiUrl: string;
  }>;
  createEditRunContext: () => MathReaderRunContext | null;
  onFork: (assistantMessageId: string) => void;
  projectDocuments: ProjectDocumentSummaryRead[];
}>;

const MessageListContext = createContext<MessageListContextValue | null>(null);

type ThreadRunPresentation = Readonly<{
  hasMoreOlderMessages: boolean;
  isRunning: boolean;
  isLoadingOlderMessages: boolean;
  loadOlderMessages: () => Promise<void>;
  reconnecting: boolean;
}>;

interface MessageListProps extends MessageListContextValue {
  chatStarted: boolean;
  footer: ReactNode;
}

export function MessageList(props: MessageListProps) {
  const value = useMemo<MessageListContextValue>(
    () => ({
      assistantRendering: props.assistantRendering,
      createEditRunContext: props.createEditRunContext,
      onFork: props.onFork,
      projectDocuments: props.projectDocuments,
    }),
    [
      props.assistantRendering,
      props.createEditRunContext,
      props.onFork,
      props.projectDocuments,
    ],
  );

  return (
    <MessageListContext.Provider value={value}>
      <ThreadPrimitive.Root className="relative min-w-0 flex-1 overflow-hidden">
        <RuntimeMessageList
          chatStarted={props.chatStarted}
          footer={props.footer}
        />
      </ThreadPrimitive.Root>
    </MessageListContext.Provider>
  );
}

function RuntimeMessageList({
  chatStarted,
  footer,
}: Pick<MessageListProps, "chatStarted" | "footer">) {
  const runPresentation = useThreadRunPresentation();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  return (
    <ThreadPrimitive.Viewport
      data-chat-transcript-viewport
      autoScroll
      className="absolute inset-0 min-w-0 overflow-x-hidden overflow-y-auto px-4 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-border [&::-webkit-scrollbar]:w-1.5"
    >
      <div
        className={`mx-auto flex w-full min-w-0 max-w-3xl flex-col gap-4 pt-6 pb-20 ${!chatStarted ? "pt-24" : ""}`}
      >
        {runPresentation.hasMoreOlderMessages ? (
          <button
            className="mx-auto rounded-full border border-border bg-card px-3 py-1.5 text-xs font-medium text-muted-foreground hover:bg-muted disabled:opacity-60"
            disabled={runPresentation.isLoadingOlderMessages}
            onClick={() => void runPresentation.loadOlderMessages()}
            type="button"
          >
            {runPresentation.isLoadingOlderMessages
              ? "Loading earlier messages…"
              : "Load earlier messages"}
          </button>
        ) : null}
        <VisibleThreadPreviewPopover key={localThreadId}>
          <ThreadPrimitive.Messages>
            {({ message }) => {
              if (message.role === "user") {
                return message.composer.isEditing ? (
                  <RuntimeUserEditComposer
                    isRunning={runPresentation.isRunning}
                  />
                ) : (
                  <RuntimeHumanMessage isRunning={runPresentation.isRunning} />
                );
              }
              if (message.role === "assistant") {
                return (
                  <RuntimeAssistantMessage
                    isRunning={runPresentation.isRunning}
                  />
                );
              }
              return null;
            }}
          </ThreadPrimitive.Messages>
        </VisibleThreadPreviewPopover>
        <RuntimeStatus presentation={runPresentation} />
      </div>
      {footer}
    </ThreadPrimitive.Viewport>
  );
}

function VisibleThreadPreviewPopover({ children }: { children: ReactNode }) {
  return (
    <CitationPreviewPopoverProvider>{children}</CitationPreviewPopoverProvider>
  );
}

function useThreadRunPresentation(): ThreadRunPresentation {
  const parserIsRunning = useAuiState((state) => state.thread.isRunning);
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const presentation = useMathReaderChatThreadPresentation(localThreadId);
  return {
    hasMoreOlderMessages: presentation.hasMoreOlderMessages,
    isRunning: parserIsRunning || presentation.activity === "running",
    isLoadingOlderMessages: presentation.isLoadingOlderMessages,
    loadOlderMessages: presentation.loadOlderMessages,
    reconnecting:
      parserIsRunning && presentation.streamConnection === "reconnecting",
  };
}

function RuntimeHumanMessage({ isRunning }: { isRunning: boolean }) {
  const context = useMessageListContext();
  const aui = useAui();
  const message = usePdfChatMessage();
  const isLast = useAuiState((state) => state.message.isLast);
  const regenerationConfig = useCurrentRegenerationRunConfig();
  const sourceHasDrafts = useHasChatAnnotationDrafts();
  if (!message || message.role !== "user") return null;
  const canReplay = message.metadata?.checkpoint_actions === undefined;
  return (
    <HumanMessage
      messageId={message.id}
      message={message}
      isLoading={isRunning}
      canEdit={!sourceHasDrafts}
      onRetry={
        canReplay && isLast && !isRunning && !sourceHasDrafts
          ? () => {
              runThreadActionIfIdle(aui.thread(), () => {
                const runConfig = regenerationConfig(message.id);
                if (!runConfig) return;
                aui.thread().startRun({
                  parentId: message.id,
                  runConfig,
                });
              });
            }
          : undefined
      }
      projectDocuments={context.projectDocuments}
    />
  );
}

function RuntimeAssistantMessage({ isRunning }: { isRunning: boolean }) {
  const context = useMessageListContext();
  const aui = useAui();
  const message = usePdfChatMessage();
  const isLast = useAuiState((state) => state.message.isLast);
  const regenerationConfig = useCurrentRegenerationRunConfig();
  const sourceHasDrafts = useHasChatAnnotationDrafts();
  const hydrateStatementCitationTarget = useStatementCitationTargetHydration(
    context.assistantRendering.apiUrl,
  );
  if (!message || message.role !== "assistant") {
    return <RuntimeAssistantMessageErrorFallback isRunning={isRunning} />;
  }
  const compaction = message.metadata?.context_snapshot?.last_compaction;
  return (
    <>
      {compaction ? (
        <div
          className="flex items-center gap-2 py-1 text-xs text-muted-foreground"
          title={`${compaction.before_tokens.toLocaleString()} tokens before, ${compaction.after_tokens.toLocaleString()} after`}
        >
          <ListRestart aria-hidden="true" className="size-4 shrink-0" />
          <span>Context automatically compacted</span>
        </div>
      ) : null}
      <AssistantMessage
        annotationEligible={isLast && !isRunning}
        canReload={
          message.metadata?.checkpoint_actions === undefined &&
          isLast &&
          !isRunning &&
          !sourceHasDrafts
        }
        onReload={() => {
          runThreadActionIfIdle(aui.thread(), () => {
            const runConfig = regenerationConfig(message.id);
            if (!runConfig) return;
            aui.message().reload({
              runConfig,
            });
          });
        }}
        messageId={message.id}
        message={message}
        isLoading={isLast && isRunning}
        onFork={
          message.metadata?.checkpoint_actions === "none"
            ? undefined
            : context.onFork
        }
        hydrateCitationTarget={hydrateStatementCitationTarget}
      />
    </>
  );
}

function RuntimeAssistantMessageErrorFallback({
  isRunning,
}: {
  isRunning: boolean;
}) {
  const aui = useAui();
  const regenerationConfig = useCurrentRegenerationRunConfig();
  const retryTargetId = useAuiState((state) => {
    const targetId = canonicalAssistantRetryTarget(
      state.message.parentId,
      state.thread.messages,
    );
    const parent = state.thread.messages.find((entry) => entry.id === targetId);
    const source = parent
      ? getExternalStoreMessages<PdfChatMessage>(parent)[0]
      : null;
    return source?.metadata?.checkpoint_actions ? null : targetId;
  });
  if (isRunning) {
    return null;
  }
  return (
    <AssistantMessageErrorFallback
      onRetry={
        retryTargetId
          ? () => {
              runThreadActionIfIdle(aui.thread(), () => {
                const runConfig = regenerationConfig(retryTargetId);
                if (!runConfig) return;
                aui.thread().startRun({
                  parentId: retryTargetId,
                  runConfig,
                });
              });
            }
          : undefined
      }
    />
  );
}

function useCurrentRegenerationRunConfig() {
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const { readAgentRuntimeSelection } = useMathReaderChatRuntime();
  return (targetMessageId: string) => {
    const runtimeSelection = readAgentRuntimeSelection(localThreadId);
    if (runtimeSelection === undefined) {
      toast.error("Choose an available model before retrying.", {
        description: "Refresh models or manage provider connections.",
      });
      return null;
    }
    return regenerationRunConfig(
      targetMessageId,
      runtimeSelection.modelRoute,
      runtimeSelection.reasoningEffort ?? undefined,
    );
  };
}

function useHasChatAnnotationDrafts() {
  return useHasPendingChatAnnotations();
}

function RuntimeUserEditComposer({ isRunning }: { isRunning: boolean }) {
  const context = useMessageListContext();
  const aui = useAui();
  const composerText = useAuiState((state) => state.composer.text);
  const sourceHasDrafts = useHasChatAnnotationDrafts();
  const original = usePdfChatMessage();
  const messageIsTooLong = isChatHumanMessageOverLimit(composerText);
  const prepareEditRunContext = (
    event: Pick<SubmitEvent<HTMLFormElement>, "preventDefault">,
  ) => {
    event.preventDefault();
    if (isRunning || messageIsTooLong || sourceHasDrafts) {
      return;
    }
    const composer = aui.composer();
    const composerState = composer.getState();
    const messageState = aui.message().getState();
    const submittedText = composerState.text.trim();
    const originalMetadata =
      original?.role === "user" ? original.metadata : undefined;
    const hasAttachments = Boolean(
      originalMetadata?.selections?.length ||
      originalMetadata?.chat_annotations?.length,
    );
    if ((!composerState.canSend || !submittedText) && !hasAttachments) return;
    const sourceText = messageState.content
      .filter((part) => part.type === "text")
      .map((part) => part.text)
      .join("\n\n");
    const sourceAttachments = messageState.attachments ?? [];
    const attachmentsUnchanged =
      composerState.attachments.length === sourceAttachments.length &&
      composerState.attachments.every(
        (attachment, index) => attachment.id === sourceAttachments[index]?.id,
      );
    if (submittedText === sourceText && attachmentsUnchanged) {
      composer.cancel();
      return;
    }
    const runContext = context.createEditRunContext();
    if (!runContext) return;
    // The native edit composer preserves a root message's explicit null parent.
    // Sending through thread.append would normalize that null to the current tail.
    const editRunConfig = {
      custom: {
        mathReader: {
          ...runContext,
          selections: originalMetadata?.selections ?? [],
          chatAnnotations: originalMetadata?.chat_annotations ?? [],
        },
      },
    };
    if (!submittedText && original) {
      void submitRuntimeAttachmentOnlyEdit(composer, {
        runConfig: editRunConfig,
        attachments: nativeEditContextAttachments(
          original.id,
          originalMetadata,
        ),
      });
    } else {
      submitRuntimeUserEdit(composer, {
        text: submittedText,
        runConfig: editRunConfig,
      });
    }
  };
  return (
    <ComposerPrimitive.Root
      onSubmitCapture={prepareEditRunContext}
      className="ml-auto flex w-full min-w-72 max-w-lg flex-col gap-2 rounded-3xl bg-muted p-2"
    >
      <ComposerPrimitive.Input
        autoFocus
        aria-invalid={messageIsTooLong}
        maxLength={CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH}
        className="min-h-20 min-w-0 resize-y rounded-2xl border border-border bg-card px-3 py-2 text-sm outline-none"
      />
      <div className="ml-auto flex items-center gap-1">
        {messageIsTooLong ? (
          <span
            aria-live="polite"
            className="mr-1 text-xs text-red-600 dark:text-red-400"
          >
            Message must be 20,000 characters or fewer.
          </span>
        ) : null}
        <ComposerPrimitive.Cancel
          render={
            <TooltipIconButton
              variant="ghost"
              className="size-8"
              tooltip="Cancel edit"
            />
          }
        >
          <X className="size-4" />
        </ComposerPrimitive.Cancel>
        <TooltipIconButton
          type="submit"
          variant="secondary"
          className="size-8"
          disabled={isRunning || messageIsTooLong || sourceHasDrafts}
          tooltip="Submit edit"
        >
          <Check className="size-4" />
        </TooltipIconButton>
      </div>
    </ComposerPrimitive.Root>
  );
}

function RuntimeStatus({
  presentation,
}: {
  presentation: ThreadRunPresentation;
}) {
  if (!presentation.isRunning) return null;
  if (presentation.reconnecting) {
    return <AssistantMessageLoading label="Reconnecting to the assistant" />;
  }
  return <AssistantMessageLoading />;
}

function usePdfChatMessage(): PdfChatMessage | null {
  return useAuiState((state) => {
    const external = getExternalStoreMessages<PdfChatMessage>(state.message);
    return external[0] ?? null;
  });
}

function useMessageListContext(): MessageListContextValue {
  const value = use(MessageListContext);
  if (!value) throw new Error("Message renderer requires MessageList.");
  return value;
}
