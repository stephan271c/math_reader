import { memo, useCallback, useState, type MouseEventHandler } from "react";
import {
  ActionBarPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
} from "@assistant-ui/react";
import { Brain, ChevronDown, Copy, GitFork, RefreshCcw } from "lucide-react";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { isToolUIPart } from "ai";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { buildToolPresentation } from "./tool-presentation";
import { toast } from "sonner";
import {
  highlightGeometryForCitationTarget,
  type CitationTarget,
} from "@/sections/chat/citations/targets";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import { useAssistantCitations } from "@/sections/chat/citations/use-assistant-citations";
import { TooltipIconButton } from "../tooltip-icon-button";

interface AssistantMessageProps {
  canReload?: boolean;
  messageId: string;
  message: AssistantChatMessage;
  isLoading: boolean;
  onReload?: MouseEventHandler<HTMLButtonElement>;
  onFork?: (assistantMessageId: string) => void;
  hydrateCitationTarget?: (target: CitationTarget) => Promise<CitationTarget>;
}

type AssistantMessageContentProps = Pick<
  AssistantMessageProps,
  "message" | "hydrateCitationTarget"
> & {
  isLoading?: boolean;
};

function hasRenderableAssistantContent(message: AssistantChatMessage): boolean {
  return message.parts.some((part) => {
    if (part.type === "text") return Boolean(part.text);
    if (part.type === "reasoning") return Boolean(part.text);
    if (isToolUIPart(part)) return true;
    return (
      part.type === "data-rag-sources" ||
      part.type === "data-statement-search-source" ||
      part.type === "data-external-source-tool-result"
    );
  });
}

export function AssistantMessageContent({
  message,
  isLoading = false,
  hydrateCitationTarget,
}: AssistantMessageContentProps) {
  const { highlightBackendDocumentRegions, reserveDocumentHighlightFocus } =
    usePdfViewerHighlights();
  const [selectedCitationId, setSelectedCitationId] = useState<string | null>(
    null,
  );
  const { annotations, citationTargets, sourceRow } = useAssistantCitations(
    message,
    isLoading,
  );
  const activityParts = message.parts.filter(
    (part) => part.type === "reasoning" || isToolUIPart(part),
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
          const highlightGeometry =
            highlightGeometryForCitationTarget(hydratedTarget);
          await highlightBackendDocumentRegions(
            hydratedTarget.documentId,
            highlightGeometry.regions,
            {
              focusReservation,
              pageIndices: highlightGeometry.pageIndices,
              navigationPageIndices: [...hydratedTarget.pageIndices],
              navigationRegions: [...hydratedTarget.regions],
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
      {!isLoading || activityParts.length > 0 ? (
        <AssistantActivity
          key={isLoading ? "running" : "complete"}
          durationSeconds={message.metadata?.duration_seconds}
          hasActivity={activityParts.length > 0}
          isLoading={isLoading}
        >
          {activityParts.map((part, index) =>
            part.type === "reasoning" ? (
              <ReasoningDisclosure
                key={`${message.id}-reasoning-${index}`}
                isStreaming={part.state === "streaming"}
                text={part.text}
              />
            ) : (
              <ToolResult
                key={`${message.id}-${part.toolCallId}`}
                part={part}
                presentation={buildToolPresentation(message, part)}
                selectedCitationId={selectedCitationId}
                onCitationClick={handleCitationClick}
              />
            ),
          )}
        </AssistantActivity>
      ) : null}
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
        ) : null;
      })}
      {sourceRow && (
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1.5 py-1 text-xs text-muted-foreground">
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

function AssistantActivity({
  children,
  durationSeconds,
  hasActivity,
  isLoading,
}: {
  children: React.ReactNode;
  durationSeconds?: number;
  hasActivity: boolean;
  isLoading: boolean;
}) {
  const label = isLoading
    ? "Working…"
    : durationSeconds === undefined
      ? "Worked"
      : `Worked for ${formatDuration(durationSeconds)}`;

  if (!hasActivity) {
    return <div className="py-1 text-sm text-muted-foreground">{label}</div>;
  }

  return (
    <details
      className="group/activity min-w-0 max-w-full"
      open={isLoading || undefined}
    >
      <summary className="flex cursor-pointer list-none items-center gap-1.5 py-1 text-sm text-muted-foreground marker:content-none focus-visible:rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <span>{label}</span>
        <ChevronDown
          aria-hidden="true"
          className="size-4 transition-transform group-open/activity:rotate-180"
        />
      </summary>
      <div className="mt-1 space-y-2 border-l border-border pl-3">
        {children}
      </div>
    </details>
  );
}

function ReasoningDisclosure({
  isStreaming,
  text,
}: {
  isStreaming: boolean;
  text: string;
}) {
  const [expanded, setExpanded] = useState(false);
  return (
    <details
      className="min-w-0 max-w-full text-sm text-muted-foreground"
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-md py-1 marker:content-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <Brain aria-hidden="true" className="size-4 shrink-0" />
        <span>{isStreaming ? "Thinking" : "Thought"}</span>
        <ChevronDown
          aria-hidden="true"
          className={`size-4 transition-transform ${expanded ? "rotate-180" : ""}`}
        />
      </summary>
      {expanded ? (
        <div className="min-w-0 max-w-full py-2 pl-6 text-xs">
          <MarkdownText>{text}</MarkdownText>
        </div>
      ) : null}
    </details>
  );
}

function formatDuration(totalSeconds: number): string {
  const seconds = Math.max(0, Math.round(totalSeconds));
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;
  const secondsLabel = `${remainingSeconds} ${remainingSeconds === 1 ? "second" : "seconds"}`;
  if (minutes === 0) return secondsLabel;
  return `${minutes} ${minutes === 1 ? "minute" : "minutes"} ${secondsLabel}`;
}

export const AssistantMessage = memo(function AssistantMessage({
  canReload = false,
  messageId,
  message,
  isLoading,
  onReload,
  onFork,
  hydrateCitationTarget,
}: AssistantMessageProps) {
  const handleFork = onFork ? () => onFork(messageId) : undefined;
  const hasCopyableText =
    !isLoading &&
    message.parts.some((part) => part.type === "text" && Boolean(part.text));
  const showActions =
    !isLoading && Boolean(hasCopyableText || handleFork || canReload);

  if (isLoading && !hasRenderableAssistantContent(message)) {
    return null;
  }

  return (
    <MessagePrimitive.Root className="assistant-message mr-auto flex w-full min-w-0 max-w-full items-start gap-2 group">
      <div className="assistant-message-body flex min-w-0 max-w-full flex-col gap-2">
        <AssistantMessageContent
          message={message}
          isLoading={isLoading}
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
      <ErrorPrimitive.Root className="flex flex-wrap items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
        <ErrorPrimitive.Message />
        {onRetry ? (
          <button
            type="button"
            onClick={onRetry}
            className="rounded-md border border-red-300 bg-card px-2 py-1 font-medium hover:bg-red-100 dark:border-red-800 dark:hover:bg-red-950/60"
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
