import { memo, useCallback, useState } from "react";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { isToolUIPart } from "ai";
import { contentToString } from "@/sections/chat/messages/chat-message-transforms";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { AssistantActionRow } from "./shared";
import { toast } from "sonner";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import { useAssistantCitations } from "@/sections/chat/citations/use-assistant-citations";
import type { RegenerateResponseTarget } from "@/sections/chat/run/use-thread-live-state";

const emptyStatementCitationTargetsByDocument: Record<
  string,
  CitationTarget[]
> = {};

interface AssistantMessageProps {
  messageId: string;
  message: AssistantChatMessage;
  isLoading: boolean;
  canRegenerate?: boolean;
  canFork?: boolean;
  onFork?: (assistantMessageId: string) => void;
  onRegenerate?: (target: RegenerateResponseTarget) => void;
  regenerateTarget?: RegenerateResponseTarget;
  showReasoning?: boolean;
  hideToolCalls?: boolean;
  statementCitationTargetsByDocument?: Record<string, CitationTarget[]>;
  hydrateCitationTarget?: (target: CitationTarget) => Promise<CitationTarget>;
}

export const AssistantMessage = memo(function AssistantMessage({
  messageId,
  message,
  isLoading,
  canRegenerate,
  canFork,
  onFork,
  onRegenerate,
  regenerateTarget,
  showReasoning = false,
  hideToolCalls = false,
  statementCitationTargetsByDocument = emptyStatementCitationTargetsByDocument,
  hydrateCitationTarget,
}: AssistantMessageProps) {
  const handleFork = onFork ? () => onFork(messageId) : undefined;
  const handleRegenerate =
    onRegenerate && regenerateTarget
      ? () => onRegenerate(regenerateTarget)
      : undefined;
  const contentString = contentToString(message);
  const {
    clearDocumentHighlights,
    highlightBackendDocumentRegions,
    reserveDocumentHighlightFocus,
  } = usePdfViewerHighlights();
  const [selectedCitationId, setSelectedCitationId] = useState<string | null>(
    null,
  );
  const {
    annotations,
    citationTargets,
    sourceRow,
    statementSearchHighlightTargetsByToolCallId,
  } = useAssistantCitations(message, statementCitationTargetsByDocument);

  const handleCitationClick = useCallback(
    (target: CitationTarget) => {
      setSelectedCitationId(target.id);
      clearDocumentHighlights({ type: "all" });
      const focusReservation = reserveDocumentHighlightFocus();
      void (async () => {
        try {
          const hydratedTarget = hydrateCitationTarget
            ? await hydrateCitationTarget(target)
            : target;
          if (!focusReservation.isCurrent()) return;
          await highlightBackendDocumentRegions(
            hydratedTarget.documentId,
            hydratedTarget.regions,
            {
              focusReservation,
              pageIndices: hydratedTarget.pageIndices,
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
      clearDocumentHighlights,
      highlightBackendDocumentRegions,
      hydrateCitationTarget,
      reserveDocumentHighlightFocus,
    ],
  );

  if (!contentString && isLoading) return null;

  return (
    <div className="mr-auto flex w-full min-w-0 max-w-full items-start gap-2 group">
      <div className="flex min-w-0 max-w-full flex-col gap-2">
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
        {(contentString.length > 0 || canFork) &&
          (canRegenerate || canFork) &&
          !isLoading && (
            <div className="opacity-0 transition-opacity group-hover:opacity-100">
              <AssistantActionRow
                content={contentString}
                isLoading={isLoading}
                handleFork={handleFork}
                handleRegenerate={handleRegenerate}
              />
            </div>
          )}
      </div>
    </div>
  );
});

export function AssistantMessageLoading() {
  return (
    <div className="flex items-start mr-auto gap-2">
      <div className="flex items-center gap-1 rounded-2xl bg-muted px-4 py-2 h-8">
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_infinite]"></div>
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_0.5s_infinite]"></div>
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_1s_infinite]"></div>
      </div>
    </div>
  );
}
