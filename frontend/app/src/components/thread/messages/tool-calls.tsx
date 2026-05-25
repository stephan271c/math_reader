import { useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, Highlighter, LoaderCircle, XCircle } from "lucide-react";
import { getToolName, type UIMessagePart } from "ai";

import { Button } from "@/components/ui/button";
import { extractCitationTargetsFromToolPayload } from "@/lib/chat-citations";
import type { PdfChatDataParts, PdfChatTools } from "@/lib/chat-types";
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
  return isComplexValue(value) ? JSON.stringify(value, null, 2) : String(value ?? "");
}

export function ToolResult({ part }: { part: ToolPart }) {
  const [isExpanded, setIsExpanded] = useState(false);
  const { highlightDocumentRegions } = usePdfViewer();
  const isDone = part.state === "output-available";
  const isError = part.state === "output-error";
  const content = isDone
    ? prettyJson(part.output)
    : isError
      ? part.errorText
      : prettyJson(part.input);
  const contentLines = content.split("\n");
  const shouldTruncate = contentLines.length > 4 || content.length > 500;
  const displayedContent =
    shouldTruncate && !isExpanded
      ? content.length > 500
        ? `${content.slice(0, 500)}...`
        : `${contentLines.slice(0, 4).join("\n")}\n...`
      : content;
  const highlightTargets = isDone
    ? extractCitationTargetsFromToolPayload(part.output).filter(
        (target) => target.regions.length > 0,
      )
    : [];

  return (
    <div
      className={cn(
        "mr-auto w-full max-w-xl rounded-2xl border border-slate-200 bg-slate-50 text-sm text-slate-700",
        isError && "border-red-200 bg-red-50 text-red-900",
      )}
    >
      <div className="flex items-center gap-2 px-3 py-2">
        {isDone ? (
          <CheckCircle2 className="size-4 text-[#2F6868]" />
        ) : isError ? (
          <XCircle className="size-4 text-red-600" />
        ) : (
          <LoaderCircle className="size-4 animate-spin text-slate-500" />
        )}
        <span>{toolTitle(part)}</span>
        <code className="ml-auto rounded bg-white px-1.5 py-0.5 text-xs text-slate-500">
          {part.toolCallId}
        </code>
      </div>

      {highlightTargets.length > 0 && (
        <div className="flex flex-wrap gap-2 border-t border-slate-200 bg-amber-50/60 px-3 py-2">
          {highlightTargets.map((target, index) => (
            <Button
              key={`${target.documentId}-${target.chunkId ?? index}`}
              type="button"
              variant="outline"
              size="sm"
              className="border-amber-300 bg-white text-amber-900 hover:bg-amber-100"
              onClick={() =>
                void highlightDocumentRegions(target.documentId, target.regions, {
                  pageIndices: target.pageIndices,
                })
              }
            >
              <Highlighter className="mr-1 size-4" />
              Highlight source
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
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-[0.16em] text-slate-500">
            {isDone ? "Output" : isError ? "Error" : "Input"}
          </span>
          {shouldTruncate && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-7 px-2 text-xs"
              onClick={() => setIsExpanded((value) => !value)}
            >
              {isExpanded ? (
                <>
                  <ChevronUp className="mr-1 size-3" />
                  Collapse
                </>
              ) : (
                <>
                  <ChevronDown className="mr-1 size-3" />
                  Expand
                </>
              )}
            </Button>
          )}
        </div>
        <pre
          className={cn(
            "overflow-x-auto whitespace-pre-wrap rounded-xl bg-white p-2 text-xs text-slate-700",
            isError && "text-red-900",
          )}
        >
          {displayedContent}
        </pre>
      </div>
    </div>
  );
}
