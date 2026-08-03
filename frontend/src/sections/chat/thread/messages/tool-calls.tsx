import { CheckCircle2, Highlighter, LoaderCircle, XCircle } from "lucide-react";
import { getToolName, type UIMessagePart } from "ai";

import { Button } from "@/components/ui/button";
import type { PdfChatDataParts, PdfChatTools } from "@/lib/chat/types";
import { cn } from "@/lib/utils";
import type { CitationHighlightTarget } from "@/sections/chat/citations/targets";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";

type PdfChatPart = UIMessagePart<PdfChatDataParts, PdfChatTools>;
type ToolPart = Extract<PdfChatPart, { toolCallId: string }>;

function toolTitle(part: ToolPart): string {
  return part.title ?? getToolName(part).replaceAll("_", " ");
}

export function ToolResult({
  part,
  statementSearchHighlightTargets,
}: {
  part: ToolPart;
  statementSearchHighlightTargets?: CitationHighlightTarget[];
}) {
  const { highlightBackendDocumentRegions } = usePdfViewerHighlights();
  const isDone = part.state === "output-available";
  const isError = part.state === "output-error";
  const stateLabel = isDone ? "Completed" : isError ? "Failed" : "In progress";
  const highlightTargets = statementSearchHighlightTargets ?? [];
  const pendingSummary =
    !isDone &&
    !isError &&
    part.input &&
    typeof part.input === "object" &&
    "summary" in part.input
      ? String(part.input.summary)
      : null;

  return (
    <div
      role="status"
      aria-label={`${toolTitle(part)}: ${stateLabel}`}
      className={cn(
        "mr-auto w-full min-w-0 max-w-xl rounded-2xl border border-slate-200 bg-slate-50 text-sm text-slate-700",
        isError && "border-red-200 bg-red-50 text-red-900",
      )}
    >
      <div className="flex min-w-0 items-start gap-2 px-3 py-2">
        {isDone ? (
          <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-[#2F6868]" />
        ) : isError ? (
          <XCircle className="mt-0.5 size-4 shrink-0 text-red-600" />
        ) : (
          <LoaderCircle className="mt-0.5 size-4 shrink-0 animate-spin text-slate-500" />
        )}
        <div className="min-w-0 flex-1">
          <p className="truncate">{toolTitle(part)}</p>
          {pendingSummary ? (
            <p className="mt-0.5 line-clamp-2 text-xs text-slate-500">
              {pendingSummary}
            </p>
          ) : isError ? (
            <p className="mt-0.5 line-clamp-2 text-xs text-red-700">
              {String(part.errorText)}
            </p>
          ) : null}
        </div>
      </div>

      {highlightTargets.length > 0 ? (
        <div className="flex min-w-0 flex-wrap gap-2 border-t border-slate-200 bg-amber-50/60 px-3 py-2">
          {highlightTargets.map((target, index) => (
            <Button
              key={`${target.documentId}-${target.label}-${index}`}
              type="button"
              variant="outline"
              size="sm"
              className="min-w-0 max-w-full border-amber-300 bg-white text-amber-900 hover:bg-amber-100"
              onClick={() =>
                void highlightBackendDocumentRegions(
                  target.documentId,
                  target.regions,
                  { pageIndices: target.pageIndices },
                )
              }
            >
              <Highlighter className="mr-1 size-4" />
              <span className="min-w-0 truncate">{target.label}</span>
            </Button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
