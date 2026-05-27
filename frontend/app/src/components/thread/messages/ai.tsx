import { useMemo, useState } from "react";
import type { Message, StatementSearchSourceData } from "@/lib/chat-types";
import { isToolUIPart } from "ai";
import { getContentString } from "../utils";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { CommandBar } from "./shared";
import { toast } from "sonner";
import {
  annotateMarkdownWithCitations,
  citationTargetsFromMessageParts,
  fallbackSourceRow,
  mergeCitationTargets,
  sourceRowTargetLabel,
  sourceRowTargetLabels,
  type CitationTarget,
} from "@/lib/chat-citations";
import { cn } from "@/lib/utils";
import { usePdfViewer } from "@/providers/PdfViewer";

export function AssistantMessage({
  message,
  isLoading,
  canRegenerate,
  handleRegenerate,
  showReasoning = false,
  hideToolCalls = false,
  statementCitationTargetsByDocument = {},
  hydrateCitationTarget,
}: {
  message: Message | undefined;
  isLoading: boolean;
  canRegenerate?: boolean;
  handleRegenerate?: () => void;
  showReasoning?: boolean;
  hideToolCalls?: boolean;
  statementCitationTargetsByDocument?: Record<string, CitationTarget[]>;
  hydrateCitationTarget?: (target: CitationTarget) => Promise<CitationTarget>;
}) {
  if (!message) return null;
  return (
    <AssistantMessageBody
      message={message}
      isLoading={isLoading}
      canRegenerate={canRegenerate}
      handleRegenerate={handleRegenerate}
      showReasoning={showReasoning}
      hideToolCalls={hideToolCalls}
      statementCitationTargetsByDocument={statementCitationTargetsByDocument}
      hydrateCitationTarget={hydrateCitationTarget}
    />
  );
}

function AssistantMessageBody({
  message,
  isLoading,
  canRegenerate,
  handleRegenerate,
  showReasoning = false,
  hideToolCalls = false,
  statementCitationTargetsByDocument = {},
  hydrateCitationTarget,
}: {
  message: Message;
  isLoading: boolean;
  canRegenerate?: boolean;
  handleRegenerate?: () => void;
  showReasoning?: boolean;
  hideToolCalls?: boolean;
  statementCitationTargetsByDocument?: Record<string, CitationTarget[]>;
  hydrateCitationTarget?: (target: CitationTarget) => Promise<CitationTarget>;
}) {
  const contentString = getContentString(message);
  const { clearDocumentHighlights, highlightDocumentRegions } = usePdfViewer();
  const [selectedCitationId, setSelectedCitationId] = useState<string | null>(
    null,
  );
  const ragCitationTargets = useMemo(
    () => citationTargetsFromMessageParts(message.parts),
    [message.parts],
  );
  const statementSearchSourcesByToolCallId = useMemo(
    () => statementSearchSourcePartsByToolCallId(message.parts),
    [message.parts],
  );
  const messageStatementDocumentId =
    message.metadata?.citation_context?.current_pdf_document_id ?? null;
  const messageStatementCitationTargets = useMemo(
    () =>
      messageStatementDocumentId
        ? (statementCitationTargetsByDocument[messageStatementDocumentId] ?? [])
        : [],
    [messageStatementDocumentId, statementCitationTargetsByDocument],
  );
  const citationTargets = useMemo(
    () =>
      mergeCitationTargets(ragCitationTargets, messageStatementCitationTargets),
    [messageStatementCitationTargets, ragCitationTargets],
  );
  const annotations = useMemo(
    () =>
      message.parts.map((part) =>
        part.type === "text" && part.text
          ? annotateMarkdownWithCitations(part.text, citationTargets, {
              currentStatementDocumentId: messageStatementDocumentId,
            })
          : null,
      ),
    [citationTargets, messageStatementDocumentId, message.parts],
  );
  const explicitChunkTargetIds = useMemo(
    () =>
      Array.from(
        new Set(
          annotations.flatMap(
            (annotation) => annotation?.explicitChunkTargetIds ?? [],
          ),
        ),
      ),
    [annotations],
  );
  const sourceRow = useMemo(
    () =>
      fallbackSourceRow(citationTargets, {
        explicitChunkTargetIds,
      }),
    [citationTargets, explicitChunkTargetIds],
  );
  const sourceRowFallbackIndexes = useMemo(
    () =>
      sourceRow?.targets.map((target, index) => {
        const displayIndex = citationTargets.findIndex(
          (candidate) => candidate.id === target.id,
        );
        return displayIndex >= 0 ? displayIndex + 1 : index + 1;
      }) ?? [],
    [citationTargets, sourceRow],
  );
  const sourceRowLabels = useMemo(
    () =>
      sourceRow
        ? sourceRowTargetLabels(
            sourceRow.targets,
            (_target, index) => sourceRowFallbackIndexes[index] ?? index + 1,
          )
        : [],
    [sourceRow, sourceRowFallbackIndexes],
  );

  const handleCitationClick = (target: CitationTarget) => {
    setSelectedCitationId(target.id);
    clearDocumentHighlights();
    void (async () => {
      try {
        const hydratedTarget = hydrateCitationTarget
          ? await hydrateCitationTarget(target)
          : target;
        await highlightDocumentRegions(
          hydratedTarget.documentId,
          hydratedTarget.regions,
          {
            pageIndices: hydratedTarget.pageIndices,
          },
        );
      } catch (error) {
        toast.error("Unable to load citation highlight.", {
          description:
            error instanceof Error ? error.message : "Please try again.",
        });
      }
    })();
  };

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
              statementSearchSource={
                statementSearchSourcesByToolCallId[part.toolCallId]
              }
            />
          ) : null;
        })}
        {sourceRow && (
          <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1.5 py-1 text-xs text-slate-500">
            <span className="min-w-0 break-words font-medium">
              {sourceRow.label}
            </span>
            {sourceRow.targets.map((target, index) => {
              const selected = selectedCitationId === target.id;
              const label = sourceRowLabels[index] ?? String(index + 1);
              const baseLabel = sourceRowTargetLabel(
                target,
                sourceRowFallbackIndexes[index] ?? index + 1,
              );
              const title = target.snippet ?? target.label;
              const hasDocumentDiscriminator = label !== baseLabel;
              return (
                <button
                  key={target.id}
                  type="button"
                  className={cn(
                    "inline-flex h-5 min-w-5 items-center justify-center rounded border px-1 text-[11px] font-semibold leading-none transition-colors",
                    selected
                      ? "border-amber-600 bg-amber-500 text-white"
                      : "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100",
                  )}
                  title={
                    hasDocumentDiscriminator
                      ? `${target.documentTitle ?? target.documentId} - ${title}`
                      : title
                  }
                  onClick={() => handleCitationClick(target)}
                >
                  [{label}]
                </button>
              );
            })}
          </div>
        )}
        {contentString.length > 0 && canRegenerate && !isLoading && (
          <div className="opacity-0 transition-opacity group-hover:opacity-100">
            <CommandBar
              content={contentString}
              isAiMessage
              isLoading={isLoading}
              handleRegenerate={handleRegenerate}
            />
          </div>
        )}
      </div>
    </div>
  );
}

function statementSearchSourcePartsByToolCallId(
  parts: Message["parts"],
): Record<string, StatementSearchSourceData> {
  const output: Record<string, StatementSearchSourceData> = {};
  for (const part of parts) {
    if (part.type !== "data-statement-search-source") continue;
    const data = part.data;
    if (
      data &&
      typeof data === "object" &&
      "toolCallId" in data &&
      typeof data.toolCallId === "string"
    ) {
      output[data.toolCallId] = data;
    }
  }
  return output;
}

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
