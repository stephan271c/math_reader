"use client";

import { memo, type ReactNode } from "react";
import { ArrowDown } from "lucide-react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";
import {
  AssistantMessage,
  AssistantMessageLoading,
} from "@/components/thread/messages/ai";
import { HumanMessage } from "@/components/thread/messages/human";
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
  assistantTextReceived: boolean;
  chatStarted: boolean;
  footer: ReactNode;
  hideToolCalls: boolean;
  isLoading: boolean;
  latestAssistantMessageId?: string;
  latestHumanMessageId?: string;
  messages: Message[];
  projectDocuments: DocumentRead[];
  showReasoning: boolean;
  showStalledStreamIndicator: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  onRegenerate: () => void;
  onSubmitEdit: (messageId: string, content: string) => void;
  onMessageRender?: (messageId: string) => void;
}

interface HumanMessageRowProps {
  canEdit: boolean;
  isLoading: boolean;
  message: Extract<Message, { role: "user" }>;
  messageId: string;
  onMessageRender?: (messageId: string) => void;
  onSubmitEdit: (messageId: string, content: string) => void;
  projectDocuments: DocumentRead[];
}

const HumanMessageRow = memo(function HumanMessageRow({
  canEdit,
  isLoading,
  message,
  messageId,
  onMessageRender,
  onSubmitEdit,
  projectDocuments,
}: HumanMessageRowProps) {
  onMessageRender?.(messageId);

  return (
    <HumanMessage
      messageId={messageId}
      message={message}
      isLoading={isLoading}
      canEdit={canEdit}
      projectDocuments={projectDocuments}
      onSubmitEdit={canEdit ? onSubmitEdit : undefined}
    />
  );
});

interface AssistantMessageRowProps {
  canRegenerate: boolean;
  hideToolCalls: boolean;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  isLoading: boolean;
  message: Extract<Message, { role: "assistant" }>;
  messageId: string;
  onMessageRender?: (messageId: string) => void;
  onRegenerate: () => void;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
}

const AssistantMessageRow = memo(function AssistantMessageRow({
  canRegenerate,
  hideToolCalls,
  hydrateCitationTarget,
  isLoading,
  message,
  messageId,
  onMessageRender,
  onRegenerate,
  showReasoning,
  statementCitationTargetsByDocument,
}: AssistantMessageRowProps) {
  onMessageRender?.(messageId);

  return (
    <AssistantMessage
      message={message}
      isLoading={isLoading}
      canRegenerate={canRegenerate}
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
                      projectDocuments={props.projectDocuments}
                      onMessageRender={props.onMessageRender}
                      onSubmitEdit={props.onSubmitEdit}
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
                      canRegenerate={
                        messageId === props.latestAssistantMessageId
                      }
                      onRegenerate={props.onRegenerate}
                      hideToolCalls={props.hideToolCalls}
                      showReasoning={props.showReasoning}
                      statementCitationTargetsByDocument={
                        props.statementCitationTargetsByDocument
                      }
                      hydrateCitationTarget={props.hydrateCitationTarget}
                      onMessageRender={props.onMessageRender}
                    />
                  );
                }

                case "system":
                  return null;
              }
            })}
            {hasNoAIOrToolMessages && null}
            {props.isLoading &&
              (!props.assistantTextReceived ||
                props.showStalledStreamIndicator) && (
                <AssistantMessageLoading />
              )}
          </>
        }
        footer={props.footer}
      />
    </StickToBottom>
  );
}
