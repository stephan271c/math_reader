import { memo, useCallback, useState, type MouseEventHandler } from "react";
import {
  ActionBarPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
} from "@assistant-ui/react";
import { Copy, GitFork, RefreshCcw } from "lucide-react";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { isToolUIPart } from "ai";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { toast } from "sonner";
import type {
  CitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import { useAssistantCitations } from "@/sections/chat/citations/use-assistant-citations";
import { TooltipIconButton } from "../tooltip-icon-button";

const emptyStatementCitationTargetsByDocument: Record<
  string,
  StatementCitationTarget[]
> = {};

interface AssistantMessageProps {
  canReload?: boolean;
  messageId: string;
  message: AssistantChatMessage;
  isLoading: boolean;
  onReload?: MouseEventHandler<HTMLButtonElement>;
  onFork?: (assistantMessageId: string) => void;
  showReasoning?: boolean;
  hideToolCalls?: boolean;
  statementCitationTargetsByDocument?: Record<
    string,
    StatementCitationTarget[]
  >;
  hydrateCitationTarget?: (target: CitationTarget) => Promise<CitationTarget>;
}

type AssistantMessageContentProps = Pick<
  AssistantMessageProps,
  | "message"
  | "showReasoning"
  | "hideToolCalls"
  | "statementCitationTargetsByDocument"
  | "hydrateCitationTarget"
> & {
  isLoading?: boolean;
};

function hasRenderableAssistantContent({
  message,
  showReasoning = false,
  hideToolCalls = false,
}: Pick<
  AssistantMessageProps,
  "message" | "showReasoning" | "hideToolCalls"
>): boolean {
  return message.parts.some((part) => {
    if (part.type === "text") return Boolean(part.text);
    if (part.type === "reasoning") {
      return showReasoning && Boolean(part.text);
    }
    if (isToolUIPart(part)) return !hideToolCalls;
    return (
      part.type === "data-rag-sources" ||
      part.type === "data-statement-search-source"
    );
  });
}

export function AssistantMessageContent({
  message,
  isLoading = false,
  showReasoning = false,
  hideToolCalls = false,
  statementCitationTargetsByDocument = emptyStatementCitationTargetsByDocument,
  hydrateCitationTarget,
}: AssistantMessageContentProps) {
  const { highlightBackendDocumentRegions, reserveDocumentHighlightFocus } =
    usePdfViewerHighlights();
  const [selectedCitationId, setSelectedCitationId] = useState<string | null>(
    null,
  );
  const {
    annotations,
    citationTargets,
    sourceRow,
    statementSearchHighlightTargetsByToolCallId,
  } = useAssistantCitations(
    message,
    statementCitationTargetsByDocument,
    isLoading,
  );

  const handleCitationClick = useCallback(
    (target: CitationTarget) => {
      setSelectedCitationId(target.id);
      const focusReservation = reserveDocumentHighlightFocus();
      void (async () => {
        try {
          const hydratedTarget = hydrateCitationTarget
            ? await hydrateCitationTarget(target)
            : target;
          if (!focusReservation.isCurrent()) return;
          await highlightBackendDocumentRegions(
            hydratedTarget.documentId,
            [...hydratedTarget.regions],
            {
              focusReservation,
              pageIndices: [...hydratedTarget.pageIndices],
            },
          );
        } catch (error) {
          if (!focusReservation.isCurrent()) return;
          toast.error("Unable to load citation highlight.", {
            description:
              error instanceof Error ? error.message : "Please try again.",
          });
        }
      })();
    },
    [
      highlightBackendDocumentRegions,
      hydrateCitationTarget,
      reserveDocumentHighlightFocus,
    ],
  );

  return (
    <>
      {message.parts.map((part, index) => {
        const annotation = annotations[index];
        return part.type === "text" && part.text ? (
          <div
            key={`${message.id}-text-${index}`}
            className="min-w-0 max-w-full py-1"
          >
            <MarkdownText
              citationTargets={citationTargets}
              selectedCitationId={selectedCitationId}
              onCitationClick={handleCitationClick}
            >
              {annotation?.markdown ?? part.text}
            </MarkdownText>
          </div>
        ) : part.type === "reasoning" && showReasoning ? (
          <div
            key={`${message.id}-reasoning-${index}`}
            className="min-w-0 max-w-full rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-600"
          >
            <MarkdownText>{part.text}</MarkdownText>
          </div>
        ) : isToolUIPart(part) && !hideToolCalls ? (
          <ToolResult
            key={`${message.id}-${part.toolCallId}`}
            part={part}
            statementSearchHighlightTargets={
              statementSearchHighlightTargetsByToolCallId[part.toolCallId]
            }
          />
        ) : null;
      })}
      {sourceRow && (
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1.5 py-1 text-xs text-slate-500">
          <span className="min-w-0 break-words font-medium">
            {sourceRow.label}
          </span>
          {sourceRow.buttons.map(({ target, label, title }) => {
            const selected = selectedCitationId === target.id;
            return (
              <CitationButton
                key={target.id}
                selected={selected}
                title={title}
                onClick={() => handleCitationClick(target)}
              >
                [{label}]
              </CitationButton>
            );
          })}
        </div>
      )}
    </>
  );
}

export const AssistantMessage = memo(function AssistantMessage({
  canReload = false,
  messageId,
  message,
  isLoading,
  onReload,
  onFork,
  showReasoning = false,
  hideToolCalls = false,
  statementCitationTargetsByDocument = emptyStatementCitationTargetsByDocument,
  hydrateCitationTarget,
}: AssistantMessageProps) {
  const handleFork = onFork ? () => onFork(messageId) : undefined;
  const hasCopyableText =
    !isLoading &&
    message.parts.some((part) => part.type === "text" && Boolean(part.text));
  const showActions =
    !isLoading && Boolean(hasCopyableText || handleFork || canReload);

  if (
    isLoading &&
    !hasRenderableAssistantContent({
      message,
      showReasoning,
      hideToolCalls,
    })
  ) {
    return null;
  }

  return (
    <MessagePrimitive.Root className="assistant-message mr-auto flex w-full min-w-0 max-w-full items-start gap-2 group">
      <div className="assistant-message-body flex min-w-0 max-w-full flex-col gap-2">
        <AssistantMessageContent
          message={message}
          isLoading={isLoading}
          showReasoning={showReasoning}
          hideToolCalls={hideToolCalls}
          statementCitationTargetsByDocument={
            statementCitationTargetsByDocument
          }
          hydrateCitationTarget={hydrateCitationTarget}
        />
        <AssistantMessageError />
        {showActions ? (
          <ActionBarPrimitive.Root className="assistant-message-actions flex items-center gap-2 opacity-0 transition-opacity group-hover:opacity-100">
            {hasCopyableText ? (
              <ActionBarPrimitive.Copy
                render={
                  <TooltipIconButton variant="ghost" tooltip="Copy content" />
                }
              >
                <Copy />
              </ActionBarPrimitive.Copy>
            ) : null}
            {handleFork ? (
              <TooltipIconButton
                variant="ghost"
                tooltip="Fork conversation"
                onClick={handleFork}
              >
                <GitFork />
              </TooltipIconButton>
            ) : null}
            {canReload ? (
              <TooltipIconButton
                variant="ghost"
                tooltip="Regenerate response"
                onClick={onReload}
              >
                <RefreshCcw />
              </TooltipIconButton>
            ) : null}
          </ActionBarPrimitive.Root>
        ) : null}
      </div>
    </MessagePrimitive.Root>
  );
});

export function AssistantMessageErrorFallback({
  onRetry,
}: {
  onRetry?: () => void;
}) {
  return (
    <MessagePrimitive.Root className="mr-auto flex w-full min-w-0 max-w-full items-start gap-2">
      <AssistantMessageError onRetry={onRetry} />
    </MessagePrimitive.Root>
  );
}

function AssistantMessageError({ onRetry }: { onRetry?: () => void }) {
  return (
    <MessagePrimitive.Error>
      <ErrorPrimitive.Root className="flex flex-wrap items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
        <ErrorPrimitive.Message />
        {onRetry ? (
          <button
            type="button"
            onClick={onRetry}
            className="rounded-md border border-red-300 bg-white px-2 py-1 font-medium hover:bg-red-100"
          >
            Retry
          </button>
        ) : null}
      </ErrorPrimitive.Root>
    </MessagePrimitive.Error>
  );
}

export function AssistantMessageLoading({
  label = "Assistant is responding",
}: {
  label?: string;
}) {
  return (
    <div
      role="status"
      aria-label={label}
      className="mr-auto flex h-10 items-center gap-1.5 px-1"
    >
      {[-270, -135, 0].map((delay) => (
        <span
          aria-hidden="true"
          className="assistant-thinking-dot size-1.5 rounded-full bg-foreground/60"
          key={delay}
          style={{ animationDelay: `${delay}ms` }}
        />
      ))}
    </div>
  );
}
