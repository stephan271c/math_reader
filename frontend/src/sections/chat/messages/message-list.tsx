"use client";

/* eslint-disable react-hooks/refs -- use-stick-to-bottom intentionally exposes DOM refs for render-time attachment. */

import type { ReactNode } from "react";
import { ArrowDown } from "lucide-react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";
import type { DocumentRead } from "@/lib/api/backend";
import type {
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import type { AssistantChatMessage, Message } from "@/lib/chat/types";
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

type MessageListPresentation = Readonly<{
  generationError: string | null;
  isBusy: boolean;
  isRunning: boolean;
  liveAssistant: Message | null;
  regeneration: ThreadRegenerationState;
  showBackgroundGeneration: boolean;
  showLoadingAssistantMessage: boolean;
}>;

type AssistantRendering = Readonly<{
  hideToolCalls: boolean;
  hydrateCitationTarget: (target: CitationTarget) => Promise<CitationTarget>;
  showReasoning: boolean;
  statementCitationTargetsByDocument: Record<string, StatementCitationTarget[]>;
}>;

type MessageActions = Readonly<{
  onFork: (assistantMessageId: string) => void;
  onRegenerate: (target: RegenerateResponseTarget) => void;
  onSubmitEdit: (messageId: string, content: string) => Promise<boolean>;
}>;

interface MessageListProps {
  actions: MessageActions;
  assistantRendering: AssistantRendering;
  canonicalMessages: Message[];
  chatStarted: boolean;
  footer: ReactNode;
  presentation: MessageListPresentation;
  projectDocuments: DocumentRead[];
}

export function MessageList(props: MessageListProps) {
  const tail = chatMessageTail(props.canonicalMessages);
  const eligibleTarget =
    props.presentation.regeneration.availability === "eligible"
      ? props.presentation.regeneration.target
      : null;
  const liveAssistant =
    props.presentation.isRunning &&
    props.presentation.liveAssistant?.role === "assistant" &&
    !props.canonicalMessages.some(
      (message) => message.id === props.presentation.liveAssistant?.id,
    )
      ? (props.presentation.liveAssistant as AssistantChatMessage)
      : null;
  const onFork = props.presentation.isBusy ? undefined : props.actions.onFork;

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
                  const onSubmitEdit =
                    !props.presentation.isBusy && messageId === tail.human?.id
                      ? props.actions.onSubmitEdit
                      : undefined;
                  const regenerateTarget =
                    !props.presentation.isBusy &&
                    eligibleTarget?.expectedAssistantMessageId === null &&
                    eligibleTarget.humanMessageId === messageId
                      ? eligibleTarget
                      : undefined;
                  return (
                    <HumanMessage
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.presentation.isBusy}
                      projectDocuments={props.projectDocuments}
                      onSubmitEdit={onSubmitEdit}
                      onRegenerate={props.actions.onRegenerate}
                      regenerateTarget={regenerateTarget}
                    />
                  );
                }

                case "assistant": {
                  const messageId = requireRenderableMessageId(message);
                  const regenerateTarget =
                    !props.presentation.isBusy &&
                    eligibleTarget?.expectedAssistantMessageId === messageId
                      ? eligibleTarget
                      : undefined;
                  return (
                    <AssistantMessage
                      key={messageId}
                      messageId={messageId}
                      message={message}
                      isLoading={props.presentation.isBusy}
                      onFork={onFork}
                      onRegenerate={props.actions.onRegenerate}
                      regenerateTarget={regenerateTarget}
                      hideToolCalls={props.assistantRendering.hideToolCalls}
                      showReasoning={props.assistantRendering.showReasoning}
                      statementCitationTargetsByDocument={
                        props.assistantRendering
                          .statementCitationTargetsByDocument
                      }
                      hydrateCitationTarget={
                        props.assistantRendering.hydrateCitationTarget
                      }
                    />
                  );
                }

                case "system":
                  return null;
              }
            })}
            {liveAssistant ? (
              <AssistantMessage
                messageId={requireRenderableMessageId(liveAssistant)}
                message={liveAssistant}
                isLoading
                onRegenerate={props.actions.onRegenerate}
                hideToolCalls={props.assistantRendering.hideToolCalls}
                showReasoning={props.assistantRendering.showReasoning}
                statementCitationTargetsByDocument={
                  props.assistantRendering.statementCitationTargetsByDocument
                }
                hydrateCitationTarget={
                  props.assistantRendering.hydrateCitationTarget
                }
              />
            ) : null}
            {props.presentation.generationError ? (
              <p className="text-sm text-amber-800" role="status">
                {props.presentation.generationError}
              </p>
            ) : null}
            {props.presentation.showBackgroundGeneration ? (
              <p className="text-sm text-muted-foreground" role="status">
                Generating in background...
              </p>
            ) : null}
            {props.presentation.showLoadingAssistantMessage ? (
              <AssistantMessageLoading />
            ) : null}
          </>
        }
        footer={props.footer}
      />
    </StickToBottom>
  );
}
