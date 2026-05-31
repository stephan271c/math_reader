import { useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Highlighter,
  LoaderCircle,
  TriangleAlert,
  XCircle,
} from "lucide-react";
import { getToolName, type UIMessagePart } from "ai";

import { Button } from "@/components/ui/button";
import { extractCitationTargetsFromToolPayload } from "@/lib/chat-citations";
import type {
  PdfChatDataParts,
  PdfChatTools,
  StatementSearchSourceData,
} from "@/lib/chat-types";
import { preferRegions, type RegionGeometry } from "@/lib/pdf-highlights";
import { cn } from "@/lib/utils";
import { usePdfViewer } from "@/providers/PdfViewer";

type PdfChatPart = UIMessagePart<PdfChatDataParts, PdfChatTools>;
type ToolPart = Extract<PdfChatPart, { toolCallId: string }>;

function isComplexValue(value: unknown): boolean {
  return Array.isArray(value) || (typeof value === "object" && value !== null);
}

function toolTitle(part: ToolPart): string {
  return part.title ?? getToolName(part).replaceAll("_", " ");
}

function prettyJson(value: unknown): string {
  return isComplexValue(value)
    ? JSON.stringify(value, null, 2)
    : String(value ?? "");
}

interface ToolHighlightTarget {
  documentId: string;
  label: string;
  regions: RegionGeometry[];
  pageIndices: number[];
}

function pageIndices(value: unknown): number[] {
  return Array.isArray(value)
    ? value.filter((item): item is number => Number.isInteger(item))
    : [];
}

function statementSearchHighlightTargets(
  source: StatementSearchSourceData | undefined,
): ToolHighlightTarget[] {
  if (!source) return [];
  return source.targets.flatMap((target, index) => {
    const regions = preferRegions({
      line_regions: target.line_regions,
      pdf_regions: target.pdf_regions,
    });
    const pages = pageIndices(target.page_indices);
    if (!regions.length && !pages.length) return [];
    return [
      {
        documentId: source.document_id,
        label: target.label || `Highlight source ${index + 1}`,
        regions,
        pageIndices: pages,
      },
    ];
  });
}

function fallbackHighlightTargets(part: ToolPart): ToolHighlightTarget[] {
  if (part.state !== "output-available") return [];
  if (getToolName(part) === "retrieve_project_context") return [];
  return extractCitationTargetsFromToolPayload(part.output)
    .filter((target) => target.regions.length > 0)
    .map((target) => ({
      documentId: target.documentId,
      label: "Highlight source",
      regions: target.regions,
      pageIndices: target.pageIndices,
    }));
}

export function ToolResult({
  part,
  statementSearchSource,
}: {
  part: ToolPart;
  statementSearchSource?: StatementSearchSourceData;
}) {
  const [isExpanded, setIsExpanded] = useState(false);
  const { highlightDocumentRegions } = usePdfViewer();
  const isDone = part.state === "output-available";
  const isError = part.state === "output-error";
  const detailId = `tool-call-details-${part.toolCallId}`;
  const content = isDone
    ? prettyJson(part.output)
    : isError
      ? part.errorText
      : prettyJson(part.input);
  const highlightTargets = statementSearchSource
    ? statementSearchHighlightTargets(statementSearchSource)
    : fallbackHighlightTargets(part);

  return (
    <div
      className={cn(
        "mr-auto w-full min-w-0 max-w-xl rounded-2xl border border-slate-200 bg-slate-50 text-sm text-slate-700",
        isError && "border-red-200 bg-red-50 text-red-900",
      )}
    >
      <button
        type="button"
        className={cn(
          "flex w-full min-w-0 items-center gap-2 rounded-2xl px-3 py-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2",
          isError
            ? "hover:bg-red-100 focus-visible:ring-red-400/40"
            : "hover:bg-slate-100 focus-visible:ring-[#2F6868]/40",
        )}
        aria-expanded={isExpanded}
        aria-controls={detailId}
        onClick={() => setIsExpanded((value) => !value)}
      >
        {isDone ? (
          <CheckCircle2 className="size-4 shrink-0 text-[#2F6868]" />
        ) : isError ? (
          <XCircle className="size-4 shrink-0 text-red-600" />
        ) : (
          <LoaderCircle className="size-4 shrink-0 animate-spin text-slate-500" />
        )}
        <span className="min-w-0 flex-1 truncate">{toolTitle(part)}</span>
        <code className="ml-auto min-w-0 max-w-[45%] shrink truncate rounded bg-white px-1.5 py-0.5 text-xs text-slate-500">
          {part.toolCallId}
        </code>
        {isError && !isExpanded && (
          <span className="inline-flex shrink-0 items-center text-red-600">
            <TriangleAlert className="size-4" aria-hidden="true" />
            <span className="sr-only">Tool call failed</span>
          </span>
        )}
        {isExpanded ? (
          <ChevronUp className="size-4 shrink-0 text-slate-500" />
        ) : (
          <ChevronDown className="size-4 shrink-0 text-slate-500" />
        )}
      </button>

      {isExpanded && (
        <div id={detailId}>
          {highlightTargets.length > 0 && (
            <div className="flex min-w-0 flex-wrap gap-2 border-t border-slate-200 bg-amber-50/60 px-3 py-2">
              {highlightTargets.map((target, index) => (
                <Button
                  key={`${target.documentId}-${target.label}-${index}`}
                  type="button"
                  variant="outline"
                  size="sm"
                  className="min-w-0 max-w-full border-amber-300 bg-white text-amber-900 hover:bg-amber-100"
                  onClick={() =>
                    void highlightDocumentRegions(
                      target.documentId,
                      target.regions,
                      {
                        pageIndices: target.pageIndices,
                      },
                    )
                  }
                >
                  <Highlighter className="mr-1 size-4" />
                  <span className="min-w-0 truncate">{target.label}</span>
                </Button>
              ))}
            </div>
          )}

          <div
            className={cn(
              "border-t border-slate-200 px-3 py-2",
              isError && "border-red-100",
            )}
          >
            <div className="mb-2 flex min-w-0 items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-[0.16em] text-slate-500">
                {isDone ? "Output" : isError ? "Error" : "Input"}
              </span>
            </div>
            <pre
              className={cn(
                "max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded-xl bg-white p-2 text-xs text-slate-700",
                isError && "text-red-900",
              )}
            >
              {content}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
