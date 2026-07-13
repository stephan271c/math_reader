"use client";

/* eslint-disable react-hooks/refs -- use-stick-to-bottom intentionally exposes DOM refs for render-time attachment. */

import type { ReactNode } from "react";
import { ArrowDown } from "lucide-react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";
import type { DocumentRead } from "@/lib/backend-api";
import type { CitationTarget } from "@/lib/chat-citation-targets";
import type { AssistantChatMessage, Message } from "@/lib/chat-types";
import { cn } from "@/lib/utils";
import { chatMessageTail } from "@/sections/chat/messages/chat-message-transforms";
import { requireRenderableMessageId } from "@/sections/chat/messages/renderable-message-id";
import type {
  RegenerateResponseTarget,
  ThreadRegenerationState,
} from "@/sections/chat/run/use-thread-live-state";
import {
  AssistantMessage,
  AssistantMessageLoading,
} from "@/sections/chat/thread/messages/ai";
import { HumanMessage } from "@/sections/chat/thread/messages/human";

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
  canonicalMessages: Message[];
  chatStarted: boolean;
  footer: ReactNode;
  generationError: string | null;
  hideToolCalls: boolean;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  isBusy: boolean;
  isRunning: boolean;
  liveAssistant: Message | null;
  projectDocuments: DocumentRead[];
  regeneration: ThreadRegenerationState;
  showBackgroundGeneration: boolean;
  showLoadingAssistantMessage: boolean;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, CitationTarget[]>;
  onFork: (assistantMessageId: string) => void;
  onRegenerate: (target: RegenerateResponseTarget) => void;
  onSubmitEdit: (messageId: string, content: string) => void;
}

export function MessageList(props: MessageListProps) {
  const tail = chatMessageTail(props.canonicalMessages);
  const eligibleTarget =
    props.regeneration.availability === "eligible"
      ? props.regeneration.target
      : null;
  const targetMatchesTail = Boolean(
    eligibleTarget &&
    tail.human?.id === eligibleTarget.humanMessageId &&
    (eligibleTarget.expectedAssistantMessageId === null
      ? !tail.assistant
      : tail.assistant?.id === eligibleTarget.expectedAssistantMessageId),
  );
  const visibleTarget = targetMatchesTail ? eligibleTarget : null;
  const liveAssistant =
    props.isRunning &&
    props.liveAssistant?.role === "assistant" &&
    !props.canonicalMessages.some(
      (message) => message.id === props.liveAssistant?.id,
    )
      ? (props.liveAssistant as AssistantChatMessage)
      : null;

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
            {props.canonicalMessages.map((message) => {
              switch (message.role) {
                case "user": {
                  const messageId = requireRenderableMessageId(message);
                  const canEdit = !props.isBusy && messageId === tail.human?.id;
                  const canRegenerate =
                    !props.isBusy &&
                    visibleTarget?.expectedAssistantMessageId === null &&
                    visibleTarget.humanMessageId === messageId;
                  return (
                    <HumanMessage
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.isBusy}
                      canEdit={canEdit}
                      canRegenerate={canRegenerate}
                      projectDocuments={props.projectDocuments}
                      onSubmitEdit={canEdit ? props.onSubmitEdit : undefined}
                      onRegenerate={
                        canRegenerate && visibleTarget
                          ? () => props.onRegenerate(visibleTarget)
                          : undefined
                      }
                    />
                  );
                }

                case "assistant": {
                  const messageId = requireRenderableMessageId(message);
                  const canRegenerate =
                    !props.isBusy &&
                    visibleTarget?.expectedAssistantMessageId === messageId;
                  return (
                    <AssistantMessage
                      key={messageId}
                      message={message}
                      isLoading={props.isBusy}
                      canFork={!props.isBusy}
                      canRegenerate={canRegenerate}
                      handleFork={
                        props.isBusy ? undefined : () => props.onFork(messageId)
                      }
                      handleRegenerate={
                        canRegenerate && visibleTarget
                          ? () => props.onRegenerate(visibleTarget)
                          : undefined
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
            {liveAssistant ? (
              <AssistantMessage
                message={liveAssistant}
                isLoading
                hideToolCalls={props.hideToolCalls}
                showReasoning={props.showReasoning}
                statementCitationTargetsByDocument={
                  props.statementCitationTargetsByDocument
                }
                hydrateCitationTarget={props.hydrateCitationTarget}
              />
            ) : null}
            {props.generationError ? (
              <p className="text-sm text-amber-800" role="status">
                {props.generationError}
              </p>
            ) : null}
            {props.showBackgroundGeneration ? (
              <p className="text-sm text-muted-foreground" role="status">
                Generating in background...
              </p>
            ) : null}
            {props.showLoadingAssistantMessage ? (
              <AssistantMessageLoading />
            ) : null}
          </>
        }
        footer={props.footer}
      />
    </StickToBottom>
  );
}
