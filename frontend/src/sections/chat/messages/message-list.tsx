"use client";

import { memo, type ReactNode } from "react";
import { ArrowDown } from "lucide-react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";
import {
  AssistantMessage,
  AssistantMessageLoading,
} from "@/sections/chat/thread/messages/ai";
import { HumanMessage } from "@/sections/chat/thread/messages/human";
import type { DocumentRead } from "@/lib/backend-api";
import type { CitationTarget } from "@/lib/chat-citation-targets";
import type { Message } from "@/lib/chat-types";
import { cn } from "@/lib/utils";
import { requireRenderableMessageId } from "./renderable-message-id";

function StickyToBottomContent(props: {
  content: ReactNode;
  footer?: ReactNode;
  className?: string;
  contentClassName?: string;
}) {
  const context = useStickToBottomContext();

  return (
    <div
      ref={context.scrollRef}
      style={{ width: "100%", height: "100%" }}
      className={props.className}
    >
      <div ref={context.contentRef} className={props.contentClassName}>
        {props.content}
      </div>
      {props.footer}
    </div>
  );
}

export function ScrollToBottom(props: { className?: string }) {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext();
  if (isAtBottom) return null;

  return (
    <Button
      variant="outline"
      className={props.className}
      onClick={() => scrollToBottom()}
    >
      <ArrowDown className="h-4 w-4" />
      <span>Scroll to bottom</span>
    </Button>
  );
}

interface MessageListProps {
  chatStarted: boolean;
  footer: ReactNode;
  hideToolCalls: boolean;
  isLoading: boolean;
  latestAssistantMessageId?: string;
  latestHumanMessageId?: string;
  retryableHumanMessageId?: string;
  messages: Message[];
  projectDocuments: DocumentRead[];
  showLoadingAssistantMessage: boolean;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  onRegenerate: () => void;
  onFork: (assistantMessageId: string) => void;
  onRetryHuman?: (messageId: string, content: string) => void;
  onSubmitEdit: (messageId: string, content: string) => void;
}

interface HumanMessageRowProps {
  canEdit: boolean;
  isLoading: boolean;
  message: Extract<Message, { role: "user" }>;
  messageId: string;
  onSubmitEdit: (messageId: string, content: string) => void;
  onRetryHuman?: (messageId: string, content: string) => void;
  projectDocuments: DocumentRead[];
  canRetry: boolean;
}

const HumanMessageRow = memo(function HumanMessageRow({
  canEdit,
  canRetry,
  isLoading,
  message,
  messageId,
  onSubmitEdit,
  onRetryHuman,
  projectDocuments,
}: HumanMessageRowProps) {
  return (
    <HumanMessage
      messageId={messageId}
      message={message}
      isLoading={isLoading}
      canEdit={canEdit}
      canRetry={canRetry}
      projectDocuments={projectDocuments}
      onSubmitEdit={canEdit ? onSubmitEdit : undefined}
      onRetry={canRetry ? onRetryHuman : undefined}
    />
  );
});

interface AssistantMessageRowProps {
  canFork: boolean;
  canRegenerate: boolean;
  hideToolCalls: boolean;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  isLoading: boolean;
  message: Extract<Message, { role: "assistant" }>;
  messageId: string;
  onFork: (assistantMessageId: string) => void;
  onRegenerate: () => void;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
}

const AssistantMessageRow = memo(function AssistantMessageRow({
  canFork,
  canRegenerate,
  hideToolCalls,
  hydrateCitationTarget,
  isLoading,
  message,
  messageId,
  onFork,
  onRegenerate,
  showReasoning,
  statementCitationTargetsByDocument,
}: AssistantMessageRowProps) {
  return (
    <AssistantMessage
      message={message}
      isLoading={isLoading}
      canRegenerate={canRegenerate}
      canFork={canFork}
      handleFork={canFork ? () => onFork(messageId) : undefined}
      handleRegenerate={canRegenerate ? onRegenerate : undefined}
      hideToolCalls={hideToolCalls}
      showReasoning={showReasoning}
      statementCitationTargetsByDocument={statementCitationTargetsByDocument}
      hydrateCitationTarget={hydrateCitationTarget}
    />
  );
});

export function MessageList(props: MessageListProps) {
  const hasNoAIOrToolMessages = !props.messages.find(
    (message: Message) => message.role === "assistant",
  );

  return (
    <StickToBottom className="relative min-w-0 flex-1 overflow-hidden">
      <StickyToBottomContent
        className={cn(
          "absolute inset-0 min-w-0 overflow-x-hidden overflow-y-auto px-4 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-slate-300 [&::-webkit-scrollbar]:w-1.5",
          !props.chatStarted && "flex flex-col items-stretch pt-24",
        )}
        contentClassName="mx-auto flex w-full min-w-0 max-w-3xl flex-col gap-4 pt-6 pb-20"
        content={
          <>
            {props.messages.map((message: Message) => {
              switch (message.role) {
                case "user": {
                  const messageId = requireRenderableMessageId(message);
                  return (
                    <HumanMessageRow
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.isLoading}
                      canEdit={messageId === props.latestHumanMessageId}
                      canRetry={messageId === props.retryableHumanMessageId}
                      projectDocuments={props.projectDocuments}
                      onSubmitEdit={props.onSubmitEdit}
                      onRetryHuman={props.onRetryHuman}
                    />
                  );
                }

                case "assistant": {
                  const messageId = requireRenderableMessageId(message);
                  return (
                    <AssistantMessageRow
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.isLoading}
                      canFork={!props.isLoading}
                      canRegenerate={
                        messageId === props.latestAssistantMessageId
                      }
                      onRegenerate={props.onRegenerate}
                      onFork={props.onFork}
                      hideToolCalls={props.hideToolCalls}
                      showReasoning={props.showReasoning}
                      statementCitationTargetsByDocument={
                        props.statementCitationTargetsByDocument
                      }
                      hydrateCitationTarget={props.hydrateCitationTarget}
                    />
                  );
                }

                case "system":
                  return null;
              }
            })}
            {hasNoAIOrToolMessages && null}
            {props.showLoadingAssistantMessage && <AssistantMessageLoading />}
          </>
        }
        footer={props.footer}
      />
    </StickToBottom>
  );
}
