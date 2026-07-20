"use client";

import {
  ComposerPrimitive,
  getExternalStoreMessages,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { ArrowDown, Check, X } from "lucide-react";
import {
  createContext,
  use,
  useMemo,
  type FormEvent,
  type ReactNode,
} from "react";

import { Button } from "@/components/ui/button";
import type { DocumentRead } from "@/lib/api/backend";
import type { PdfChatMessage } from "@/lib/chat/types";
import type {
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import {
  AssistantMessage,
  AssistantMessageErrorFallback,
  AssistantMessageLoading,
} from "@/sections/chat/thread/messages/ai";
import { HumanMessage } from "@/sections/chat/thread/messages/human";
import { TooltipIconButton } from "@/sections/chat/thread/tooltip-icon-button";
import type { MathReaderRunContext } from "@/sections/chat/runtime/chat-runtime-provider";

type MessageListContextValue = Readonly<{
  assistantRendering: Readonly<{
    hideToolCalls: boolean;
    hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
    showReasoning: boolean;
    statementCitationTargetsByDocument: Record<
      string,
      StatementCitationTarget[]
    >;
  }>;
  createEditRunContext: (
    message: PdfChatMessage,
  ) => MathReaderRunContext | null;
  onFork: (assistantMessageId: string) => void;
  projectDocuments: DocumentRead[];
}>;

const MessageListContext = createContext<MessageListContextValue | null>(null);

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
        <ThreadPrimitive.Viewport
          autoScroll
          className="absolute inset-0 min-w-0 overflow-x-hidden overflow-y-auto px-4 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-slate-300 [&::-webkit-scrollbar]:w-1.5"
        >
          <div
            className={`mx-auto flex w-full min-w-0 max-w-3xl flex-col gap-4 pt-6 pb-20 ${!props.chatStarted ? "pt-24" : ""}`}
          >
            <ThreadPrimitive.Messages
              components={{
                UserMessage: RuntimeHumanMessage,
                AssistantMessage: RuntimeAssistantMessage,
                UserEditComposer: RuntimeUserEditComposer,
              }}
            />
            <RuntimeStatus />
          </div>
          {props.footer}
        </ThreadPrimitive.Viewport>
      </ThreadPrimitive.Root>
    </MessageListContext.Provider>
  );
}

export function ScrollToBottom(props: { className?: string }) {
  return (
    <ThreadPrimitive.ScrollToBottom
      className={props.className}
      render={<Button variant="outline" />}
    >
      <ArrowDown className="h-4 w-4" />
      <span>Scroll to bottom</span>
    </ThreadPrimitive.ScrollToBottom>
  );
}

function RuntimeHumanMessage() {
  const context = useMessageListContext();
  const aui = useAui();
  const message = usePdfChatMessage();
  const isRunning = useAuiState((state) => state.thread.isRunning);
  const isLast = useAuiState((state) => state.message.isLast);
  if (!message || message.role !== "user") return null;
  return (
    <HumanMessage
      messageId={message.id}
      message={message}
      isLoading={isRunning}
      onEdit={() => {
        context.createEditRunContext(message);
      }}
      onRetry={
        isLast && !isRunning
          ? () => aui.thread().startRun({ parentId: message.id })
          : undefined
      }
      projectDocuments={context.projectDocuments}
    />
  );
}

function RuntimeAssistantMessage() {
  const context = useMessageListContext();
  const message = usePdfChatMessage();
  const isRunning = useAuiState((state) => state.thread.isRunning);
  const isLast = useAuiState((state) => state.message.isLast);
  if (!message || message.role !== "assistant") {
    return <AssistantMessageErrorFallback />;
  }
  return (
    <AssistantMessage
      canReload={isLast}
      messageId={message.id}
      message={message}
      isLoading={isRunning}
      onFork={context.onFork}
      hideToolCalls={context.assistantRendering.hideToolCalls}
      showReasoning={context.assistantRendering.showReasoning}
      statementCitationTargetsByDocument={
        context.assistantRendering.statementCitationTargetsByDocument
      }
      hydrateCitationTarget={context.assistantRendering.hydrateCitationTarget}
    />
  );
}

function RuntimeUserEditComposer() {
  const context = useMessageListContext();
  const aui = useAui();
  const message = usePdfChatMessage();
  const onSubmit = (event: FormEvent<HTMLFormElement>) => {
    if (!message) {
      event.preventDefault();
      return;
    }
    const runContext = context.createEditRunContext(message);
    if (!runContext) {
      event.preventDefault();
      return;
    }
    aui.composer().setRunConfig({ custom: { mathReader: runContext } });
  };
  return (
    <ComposerPrimitive.Root
      onSubmitCapture={onSubmit}
      className="ml-auto flex w-full min-w-72 max-w-lg flex-col gap-2 rounded-3xl bg-muted p-2"
    >
      <ComposerPrimitive.Input
        autoFocus
        className="min-h-20 min-w-0 resize-y rounded-2xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none"
      />
      <div className="ml-auto flex items-center gap-1">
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
        <ComposerPrimitive.Send
          render={
            <TooltipIconButton
              variant="secondary"
              className="size-8"
              tooltip="Submit edit"
            />
          }
        >
          <Check className="size-4" />
        </ComposerPrimitive.Send>
      </div>
    </ComposerPrimitive.Root>
  );
}

function RuntimeStatus() {
  const isRunning = useAuiState((state) => state.thread.isRunning);
  const messages = useAuiState((state) => state.thread.messages);
  const last = messages.at(-1);
  if (!isRunning || last?.role === "assistant") return null;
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
