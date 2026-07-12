"use client";

import type { ReactNode } from "react";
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
  interruptedResponse?: Readonly<{
    humanMessageId: string;
    provisionalAssistantMessageId: string;
  }> | null;
  latestAssistantMessageId?: string;
  latestHumanMessageId?: string;
  messages: Message[];
  projectDocuments: DocumentRead[];
  showLoadingAssistantMessage: boolean;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  onRegenerate: () => void;
  onFork: (assistantMessageId: string) => void;
  onRetryHuman?: (messageId: string) => void;
  onSubmitEdit: (messageId: string, content: string) => void;
}

export function MessageList(props: MessageListProps) {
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
                  const canEdit = messageId === props.latestHumanMessageId;
                  const canRetry = canEdit && Boolean(props.onRetryHuman);
                  return (
                    <HumanMessage
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.isLoading}
                      canEdit={canEdit}
                      canRetry={canRetry}
                      projectDocuments={props.projectDocuments}
                      onSubmitEdit={canEdit ? props.onSubmitEdit : undefined}
                      onRetry={canRetry ? props.onRetryHuman : undefined}
                    />
                  );
                }

                case "assistant": {
                  const messageId = requireRenderableMessageId(message);
                  const isInterrupted =
                    messageId ===
                    props.interruptedResponse?.provisionalAssistantMessageId;
                  const canFork = !props.isLoading && !isInterrupted;
                  const canRegenerate =
                    messageId === props.latestAssistantMessageId &&
                    !isInterrupted;
                  return (
                    <AssistantMessage
                      key={messageId}
                      message={message}
                      isLoading={props.isLoading}
                      canFork={canFork}
                      canRegenerate={canRegenerate}
                      handleFork={
                        canFork ? () => props.onFork(messageId) : undefined
                      }
                      handleRegenerate={
                        canRegenerate ? props.onRegenerate : undefined
                      }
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
            {props.interruptedResponse ? (
              <p className="text-sm text-amber-800" role="status">
                Response interrupted{" "}
                {props.onRetryHuman ? (
                  <Button
                    className="h-auto p-0 text-amber-900 underline"
                    onClick={() =>
                      props.onRetryHuman?.(
                        props.interruptedResponse!.humanMessageId,
                      )
                    }
                    type="button"
                    variant="link"
                  >
                    Retry
                  </Button>
                ) : null}
              </p>
            ) : null}
            {props.showLoadingAssistantMessage && <AssistantMessageLoading />}
          </>
        }
        footer={props.footer}
      />
    </StickToBottom>
  );
}
