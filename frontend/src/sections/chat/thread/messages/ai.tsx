import { formatAssistantDuration } from "./assistant-duration";
import { memo, useCallback, useState, type MouseEventHandler } from "react";
import {
  ActionBarPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  useAuiState,
} from "@assistant-ui/react";
import { Brain, ChevronDown, Copy, GitFork, RefreshCcw } from "lucide-react";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { isToolUIPart } from "ai";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { buildToolPresentation } from "./tool-presentation";
import { SavedArtifactResult } from "./saved-artifact-result";
import { toast } from "sonner";
import {
  highlightGeometryForCitationTarget,
  type CitationTarget,
} from "@/sections/chat/citations/targets";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import { useAssistantCitations } from "@/sections/chat/citations/use-assistant-citations";
import { TooltipIconButton } from "../tooltip-icon-button";
import { chatStreamErrorValue } from "@/lib/chat/chat-stream-error";
import { ChatAnnotationSource } from "@/sections/chat/annotations/chat-annotations";

interface AssistantMessageProps {
  annotationEligible?: boolean;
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
  "message" | "hydrateCitationTarget" | "annotationEligible"
> & {
  isLoading?: boolean;
};

type AssistantPart = AssistantChatMessage["parts"][number];
type IndexedAssistantPart = {
  part: AssistantPart;
  index: number;
};
type AssistantTranscriptSegment =
  | {
      type: "activity";
      activityIndex: number;
      parts: IndexedAssistantPart[];
    }
  | { type: "part"; part: AssistantPart; index: number };

const MAX_ASSISTANT_ACTIVITY_DURATION_MS = 7 * 24 * 60 * 60 * 1_000;

function boundedDuration(value: unknown): number | null {
  return Number.isSafeInteger(value) &&
    typeof value === "number" &&
    value >= 0 &&
    value <= MAX_ASSISTANT_ACTIVITY_DURATION_MS
    ? value
    : null;
}

function reasoningDurationMs(part: {
  providerMetadata?: unknown;
}): number | null {
  const providerMetadata = part.providerMetadata;
  if (!providerMetadata || typeof providerMetadata !== "object") return null;
  const mathReader = (providerMetadata as { mathReader?: unknown }).mathReader;
  if (!mathReader || typeof mathReader !== "object") return null;
  return boundedDuration((mathReader as { durationMs?: unknown }).durationMs);
}

function activitySegmentDurationsMs(
  value: unknown,
  segmentCount: number,
): number[] | null {
  if (!Array.isArray(value) || value.length !== segmentCount) return null;
  const durations = value.map(boundedDuration);
  return durations.every((duration) => duration !== null)
    ? (durations as number[])
    : null;
}

function assistantPartId(part: AssistantPart, index: number): string {
  if ("id" in part && typeof part.id === "string") return part.id;
  if (isToolUIPart(part)) {
    const mathReader = part.callProviderMetadata?.mathReader;
    if (
      mathReader &&
      typeof mathReader === "object" &&
      typeof mathReader.partId === "string"
    ) {
      return mathReader.partId;
    }
    return part.toolCallId;
  }
  if ("providerMetadata" in part) {
    const mathReader = part.providerMetadata?.mathReader;
    if (
      mathReader &&
      typeof mathReader === "object" &&
      typeof mathReader.partId === "string"
    ) {
      return mathReader.partId;
    }
  }
  return `${part.type}-${index}`;
}

function assistantTranscriptSegments(
  parts: AssistantChatMessage["parts"],
): AssistantTranscriptSegment[] {
  const segments: AssistantTranscriptSegment[] = [];
  let pendingNonTextParts: IndexedAssistantPart[] = [];
  let activityIndex = 0;

  const flushNonTextParts = () => {
    if (pendingNonTextParts.length === 0) return;
    if (
      pendingNonTextParts.some(
        ({ part }) => part.type === "reasoning" || isToolUIPart(part),
      )
    ) {
      segments.push({
        type: "activity",
        activityIndex,
        parts: pendingNonTextParts,
      });
      activityIndex += 1;
    } else {
      segments.push(
        ...pendingNonTextParts.map(({ part, index }) => ({
          type: "part" as const,
          part,
          index,
        })),
      );
    }
    pendingNonTextParts = [];
  };

  for (const [index, part] of parts.entries()) {
    if (part.type === "text" && part.text) {
      flushNonTextParts();
      segments.push({ type: "part", part, index });
    } else {
      pendingNonTextParts.push({ part, index });
    }
  }
  flushNonTextParts();
  return segments;
}

function hasRenderableAssistantContent(message: AssistantChatMessage): boolean {
  return message.parts.some((part) => {
    if (part.type === "text") return Boolean(part.text);
    if (part.type === "reasoning") return Boolean(part.text);
    if (isToolUIPart(part)) return true;
    return (
      part.type === "data-rag-sources" ||
      part.type === "data-statement-search-source" ||
      part.type === "data-external-source-tool-result" ||
      part.type === "data-saved-artifact-result"
    );
  });
}

export function AssistantMessageContent({
  message,
  isLoading = false,
  annotationEligible = false,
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
  const transcriptSegments = assistantTranscriptSegments(message.parts);
  const lastActivitySegmentIndex = transcriptSegments.findLastIndex(
    (segment) => segment.type === "activity",
  );
  const activitySegmentCount = transcriptSegments.reduce(
    (count, segment) => count + Number(segment.type === "activity"),
    0,
  );
  const persistedActivitySegmentDurationsMs = activitySegmentDurationsMs(
    message.metadata?.activity_segment_durations_ms,
    activitySegmentCount,
  );

  const handleCitationClick = useCallback(
    (target: CitationTarget) => {
      if (target.kind === "external-source") return;
      setSelectedCitationId(target.id);
      const focusReservation = reserveDocumentHighlightFocus();
      void (async () => {
        try {
          const hydratedTarget = hydrateCitationTarget
            ? await hydrateCitationTarget(target)
            : target;
          if (!focusReservation.isCurrent()) return;
          if (hydratedTarget.kind === "external-source") return;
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
      {transcriptSegments.map((segment, segmentIndex) => {
        if (segment.type === "activity") {
          const first = segment.parts[0];
          const isLastActivity = segmentIndex === lastActivitySegmentIndex;
          const segmentDurationMs =
            persistedActivitySegmentDurationsMs?.[segment.activityIndex] ??
            null;
          return (
            <AssistantActivity
              key={`${message.id}-activity-${assistantPartId(first.part, first.index)}`}
              active={
                isLastActivity &&
                isLoading &&
                persistedActivitySegmentDurationsMs === null
              }
              durationMs={segmentDurationMs}
            >
              {segment.parts.map(({ part, index }) => {
                if (part.type === "reasoning") {
                  return (
                    <ReasoningDisclosure
                      key={`${message.id}-reasoning-${assistantPartId(part, index)}`}
                      isStreaming={part.state === "streaming"}
                      text={part.text}
                      durationMs={reasoningDurationMs(part)}
                      interrupted={part.state === "streaming" && !isLoading}
                    />
                  );
                }
                if (isToolUIPart(part)) {
                  return (
                    <ToolResult
                      key={`${message.id}-tool-${assistantPartId(part, index)}`}
                      messageId={message.id}
                      part={part}
                      presentation={buildToolPresentation(message, part)}
                      selectedCitationId={selectedCitationId}
                      onCitationClick={handleCitationClick}
                    />
                  );
                }
                if (part.type === "data-saved-artifact-result") {
                  return (
                    <SavedArtifactResult
                      key={`${message.id}-artifact-${assistantPartId(part, index)}`}
                      receipt={part.data}
                    />
                  );
                }
                return null;
              })}
            </AssistantActivity>
          );
        }

        const { part, index } = segment;
        if (part.type === "data-saved-artifact-result") {
          return (
            <SavedArtifactResult
              key={`${message.id}-artifact-${assistantPartId(part, index)}`}
              receipt={part.data}
            />
          );
        }
        const annotation = annotations[index];
        return part.type === "text" && part.text ? (
          <div
            key={`${message.id}-text-${assistantPartId(part, index)}`}
            className="min-w-0 max-w-full py-1"
          >
            <ChatAnnotationSource
              messageId={message.id}
              bodyIndex={index}
              eligible={annotationEligible && part.state !== "streaming"}
            >
              <MarkdownText
                citationTargets={citationTargets}
                selectedCitationId={selectedCitationId}
                onCitationClick={handleCitationClick}
              >
                {annotation?.markdown ?? part.text}
              </MarkdownText>
            </ChatAnnotationSource>
          </div>
        ) : null;
      })}
      {sourceRow && (
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1.5 py-1 text-xs text-muted-foreground">
          <span className="min-w-0 break-words font-medium">
            {sourceRow.label}
          </span>
          {sourceRow.buttons.map(({ target, label }) => {
            const selected = selectedCitationId === target.id;
            return (
              <CitationButton
                key={target.id}
                selected={selected}
                target={target}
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
  active,
  children,
  durationMs,
}: {
  active: boolean;
  children: React.ReactNode;
  durationMs: number | null;
}) {
  const [open, setOpen] = useState(active);
  const label = active
    ? "Working…"
    : durationMs === null
      ? "Work details"
      : `Worked for ${formatAssistantDuration(durationMs)}`;

  return (
    <details
      className="group/activity min-w-0 max-w-full"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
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
  durationMs,
  interrupted,
  isStreaming,
  text,
}: {
  durationMs: number | null;
  interrupted: boolean;
  isStreaming: boolean;
  text: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const label = interrupted
    ? "Thinking interrupted"
    : isStreaming
      ? "Thinking"
      : durationMs === null
        ? "Thought details"
        : `Thought for ${formatAssistantDuration(durationMs)}`;
  return (
    <details
      className="min-w-0 max-w-full text-sm text-muted-foreground"
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-md py-1 marker:content-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <Brain aria-hidden="true" className="size-4 shrink-0" />
        <span>{label}</span>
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

export const AssistantMessage = memo(function AssistantMessage({
  annotationEligible = false,
  canReload = false,
  messageId,
  message,
  isLoading,
  onReload,
  onFork,
  hydrateCitationTarget,
}: AssistantMessageProps) {
  const hasTerminalError = useAuiState(
    (state) =>
      state.message.status?.type === "incomplete" &&
      state.message.status.reason === "error",
  );
  const handleFork = onFork ? () => onFork(messageId) : undefined;
  const hasCopyableText =
    !isLoading &&
    message.parts.some((part) => part.type === "text" && Boolean(part.text));
  const showActions =
    !isLoading && Boolean(hasCopyableText || handleFork || canReload);

  if (
    isLoading &&
    !hasTerminalError &&
    !hasRenderableAssistantContent(message)
  ) {
    return null;
  }

  return (
    <MessagePrimitive.Root className="assistant-message mr-auto flex w-full min-w-0 max-w-full items-start gap-2 group">
      <div className="assistant-message-body flex min-w-0 max-w-full flex-col gap-2">
        <AssistantMessageContent
          annotationEligible={annotationEligible}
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
  const error = useAuiState((state) =>
    state.message.status?.type === "incomplete" &&
    state.message.status.reason === "error"
      ? state.message.status.error
      : null,
  );
  const streamError = chatStreamErrorValue(error);
  return (
    <MessagePrimitive.Error>
      <ErrorPrimitive.Root className="flex flex-wrap items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
        <ErrorPrimitive.Message />
        {streamError ? (
          <span className="text-xs text-red-700/80 dark:text-red-300/80">
            Reference{" "}
            <code
              aria-label={`Support reference ${streamError.streamId}`}
              className="select-all font-mono"
            >
              {streamError.streamId}
            </code>
          </span>
        ) : null}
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
