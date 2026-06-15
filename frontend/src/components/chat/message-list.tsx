"use client";

import type { ReactNode } from "react";
import { ArrowDown } from "lucide-react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";
import {
  AssistantMessage,
  AssistantMessageLoading,
} from "@/components/thread/messages/ai";
import { HumanMessage } from "@/components/thread/messages/human";
import type { DocumentRead } from "@/lib/backend-api";
import type { CitationTarget } from "@/lib/chat-citations";
import type { Message } from "@/lib/chat-types";
import { cn } from "@/lib/utils";

type AssistantChatMessage = Message & { role: "assistant" };
type HumanChatMessage = Message & { role: "user" };

function isAssistantChatMessage(
  message: Message,
): message is AssistantChatMessage {
  return message.role === "assistant";
}

function isHumanChatMessage(message: Message): message is HumanChatMessage {
  return message.role === "user";
}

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
}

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
            {props.messages.map((message: Message, index: number) => {
              switch (message.role) {
                case "user": {
                  if (!isHumanChatMessage(message)) {
                    throw new Error("Expected user message in user branch.");
                  }

                  return (
                    <HumanMessage
                      key={message.id || `${message.role}-${index}`}
                      message={message}
                      isLoading={props.isLoading}
                      canEdit={message.id === props.latestHumanMessageId}
                      projectDocuments={props.projectDocuments}
                      onSubmitEdit={(content) => {
                        if (message.id) props.onSubmitEdit(message.id, content);
                      }}
                    />
                  );
                }

                case "assistant": {
                  if (!isAssistantChatMessage(message)) {
                    throw new Error(
                      "Expected assistant message in assistant branch.",
                    );
                  }

                  return (
                    <AssistantMessage
                      key={message.id || `${message.role}-${index}`}
                      message={message}
                      isLoading={props.isLoading}
                      canRegenerate={
                        message.id === props.latestAssistantMessageId
                      }
                      handleRegenerate={props.onRegenerate}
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

                default: {
                  const exhaustiveRole: never = message.role;
                  return exhaustiveRole;
                }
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
