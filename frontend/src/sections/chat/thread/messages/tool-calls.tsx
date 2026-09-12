import { CheckCircle2, ChevronDown, LoaderCircle, XCircle } from "lucide-react";
import { getToolName, type UIMessagePart } from "ai";
import type { ReactNode } from "react";

import type { PdfChatDataParts, PdfChatTools } from "@/lib/chat/types";
import { cn } from "@/lib/utils";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import type {
  ToolPresentation,
  ToolSourcePreview,
} from "@/sections/chat/thread/messages/tool-presentation";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";

type PdfChatPart = UIMessagePart<PdfChatDataParts, PdfChatTools>;
type ToolPart = Extract<PdfChatPart, { toolCallId: string }>;

function toolTitle(part: ToolPart): string {
  return (
    part.title ??
    (part.type === "tool-read_source" || part.type === "tool-read_file"
      ? "Reading source"
      : getToolName(part).replaceAll("_", " "))
  );
}

export function ToolResult({
  messageId,
  part,
  presentation,
  selectedCitationId,
  onCitationClick,
}: {
  messageId: string;
  part: ToolPart;
  presentation?: ToolPresentation | null;
  selectedCitationId?: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}) {
  const isDone = part.state === "output-available";
  const isError = part.state === "output-error";
  const isExpandable = isDone && Boolean(presentation);
  const stateLabel = isDone ? "Completed" : isError ? "Failed" : "In progress";
  const inputSummary =
    part.input && typeof part.input === "object" && "summary" in part.input
      ? String(part.input.summary)
      : null;
  const visibleInputSummary = inputSummary;
  const header = (
    <div className="flex min-w-0 items-start gap-2 px-3 py-2">
      {isDone ? (
        <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-brand" />
      ) : isError ? (
        <XCircle className="mt-0.5 size-4 shrink-0 text-red-600 dark:text-red-400" />
      ) : (
        <LoaderCircle className="mt-0.5 size-4 shrink-0 animate-spin text-muted-foreground" />
      )}
      <div className="min-w-0 flex-1">
        <p className="truncate">{toolTitle(part)}</p>
        {visibleInputSummary ? (
          <p className="mt-0.5 line-clamp-2 text-xs text-muted-foreground">
            {visibleInputSummary}
          </p>
        ) : isError ? (
          <p className="mt-0.5 line-clamp-2 text-xs text-red-700 dark:text-red-300">
            {String(part.errorText)}
          </p>
        ) : null}
        {isError && visibleInputSummary ? (
          <p className="mt-0.5 line-clamp-2 text-xs text-red-700 dark:text-red-300">
            {String(part.errorText)}
          </p>
        ) : null}
      </div>
      {isExpandable ? (
        <ChevronDown
          aria-hidden="true"
          className="mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-180"
        />
      ) : null}
    </div>
  );
  const className = cn(
    "mr-auto w-full min-w-0 max-w-xl rounded-2xl border border-brand/20 bg-brand/10 text-sm text-foreground/80 dark:border-border dark:bg-muted",
    isError &&
      "border-red-200 bg-red-50 text-red-900 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200",
  );

  if (isExpandable && presentation) {
    return (
      <details
        role="status"
        aria-label={`${toolTitle(part)}: ${stateLabel}`}
        className={cn(className, "group")}
      >
        <summary className="cursor-pointer list-none rounded-2xl marker:content-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/35">
          {header}
        </summary>
        <ToolPresentationDetails
          messageId={messageId}
          presentation={presentation}
          selectedCitationId={selectedCitationId ?? null}
          onCitationClick={onCitationClick}
        />
      </details>
    );
  }

  return (
    <div
      role="status"
      aria-label={`${toolTitle(part)}: ${stateLabel}`}
      className={className}
    >
      {header}
    </div>
  );
}

function SourceResultsWindow({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <div
      role="region"
      aria-label={label}
      tabIndex={0}
      className="max-h-[min(32rem,60dvh)] space-y-2 overflow-y-auto overscroll-contain border-t border-border px-3 py-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/35 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-border [&::-webkit-scrollbar]:w-1.5"
    >
      {children}
    </div>
  );
}

function ToolPresentationDetails({
  messageId,
  presentation,
  selectedCitationId,
  onCitationClick,
}: {
  messageId: string;
  presentation: ToolPresentation;
  selectedCitationId: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}) {
  if (presentation.kind === "retrieve") {
    return (
      <SourceResultsWindow label="Retrieved context sources">
        {presentation.sources.length ? (
          presentation.sources.map((source, index) => (
            <SourcePreviewRow
              key={source.target?.id ?? `source-${index}`}
              source={source}
              index={index}
              selectedCitationId={selectedCitationId}
              onCitationClick={onCitationClick}
            />
          ))
        ) : (
          <p className="text-xs text-muted-foreground">
            No source previews returned.
          </p>
        )}
      </SourceResultsWindow>
    );
  }

  if (presentation.kind === "read") {
    const { result } = presentation;
    const effectiveEnd = result.requested_offset + result.effective_limit - 1;
    return (
      <div className="space-y-2 border-t border-border px-3 py-2">
        {presentation.documentLabel ? (
          <p className="text-xs font-medium text-muted-foreground">
            {presentation.documentLabel}
          </p>
        ) : null}
        <p className="text-xs text-muted-foreground">
          Requested lines {result.requested_offset}–{effectiveEnd}; read lines{" "}
          {result.start_line}–{result.end_line} of {result.total_lines}.
        </p>
        <p className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-card p-2 text-xs text-foreground/80">
          {result.preview}
        </p>
        {presentation.target ? (
          <>
            <p className="text-xs text-muted-foreground">
              Source marks the exact returned line range.
            </p>
            <div className="flex flex-wrap gap-1.5">
              <SourceMarker
                index={0}
                target={presentation.target}
                selected={selectedCitationId === presentation.target.id}
                onCitationClick={onCitationClick}
              />
            </div>
          </>
        ) : (
          <p className="text-xs text-muted-foreground">
            No navigable highlight is available for this line range.
          </p>
        )}
      </div>
    );
  }

  if (presentation.kind === "statement") {
    return (
      <div className="space-y-2 border-t border-border px-3 py-2">
        {presentation.sources.length ? (
          presentation.sources.map(
            ({ source, target, documentLabel }, index) => (
              <div className="space-y-2" key={target.id}>
                <div className="flex min-w-0 items-center gap-2">
                  <p className="min-w-0 flex-1 font-medium">{source.name}</p>
                  <SourceMarker
                    index={index}
                    target={target}
                    selected={selectedCitationId === target.id}
                    onCitationClick={onCitationClick}
                  />
                </div>
                {documentLabel ? (
                  <p className="text-xs text-muted-foreground">
                    {documentLabel}
                  </p>
                ) : null}
                {source.snippet ? (
                  <p className="whitespace-pre-wrap break-words text-xs">
                    {source.snippet}
                  </p>
                ) : null}
              </div>
            ),
          )
        ) : (
          <p className="text-xs text-muted-foreground">
            No matching statement found.
          </p>
        )}
      </div>
    );
  }

  if (presentation.kind === "external-source") {
    const { result } = presentation;
    return (
      <SourceResultsWindow label="External source results">
        {result.source_statuses.map((item) =>
          item.status === "success" ? null : (
            <p key={item.source} className="text-xs text-muted-foreground">
              {externalSourceLabel(item.source)}:{" "}
              {externalSourceStatusLabel(item.status)}
            </p>
          ),
        )}
        {result.entries.length ? (
          result.entries.map((entry, index) => (
            <div
              key={
                entry.sourceRef
                  ? `${messageId}:${entry.sourceRef}`
                  : `${entry.source}-${entry.source_key}-${entry.section ?? "article"}-${index}`
              }
              id={
                entry.sourceRef
                  ? `${messageId}-external-source-${entry.sourceRef}`
                  : undefined
              }
              className="min-w-0 rounded-lg bg-card p-2 text-xs"
            >
              <div className="flex min-w-0 items-start gap-2">
                <div className="min-w-0 flex-1">
                  <a
                    href={entry.canonical_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-medium text-foreground underline decoration-border underline-offset-2 hover:decoration-foreground"
                  >
                    {entry.title}
                  </a>
                  <p className="mt-0.5 text-muted-foreground">
                    {externalSourceLabel(entry.source)}
                    {entry.section ? ` · ${entry.section}` : ""}
                  </p>
                  {entry.source === "wikipedia" ? (
                    <p className="mt-0.5 text-muted-foreground">
                      Wikipedia contributors · CC BY-SA
                    </p>
                  ) : null}
                </div>
              </div>
              <div className="mt-2 max-h-48 overflow-auto break-words text-foreground/80">
                <MarkdownText
                  presentation="citation-preview"
                  suppressLinksAndImages
                >
                  {entry.previewMarkdown}
                </MarkdownText>
              </div>
            </div>
          ))
        ) : result.source_statuses.every(
            (item) => item.status === "success",
          ) ? (
          <p className="text-xs text-muted-foreground">
            No external-source passages returned.
          </p>
        ) : null}
      </SourceResultsWindow>
    );
  }

  const { result } = presentation;
  return (
    <div className="space-y-2 border-t border-border px-3 py-2">
      <p className="text-xs text-muted-foreground">
        {result.document_count} document
        {result.document_count === 1 ? "" : "s"} returned
        {result.truncated ? "; more are available" : ""}.
      </p>
      {result.documents.length ? (
        <ul className="space-y-1 text-xs">
          {result.documents.map((document, index) => (
            <li key={`${document.title}-${index}`} className="flex gap-2">
              <span className="min-w-0 flex-1 truncate">{document.title}</span>
              <span className="shrink-0 text-muted-foreground">
                {documentStatusLabel(document.status)}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
      {result.omitted_count ? (
        <p className="text-xs text-muted-foreground">
          and {result.omitted_count} more
        </p>
      ) : null}
    </div>
  );
}

function SourcePreviewRow({
  source,
  index,
  selectedCitationId,
  onCitationClick,
}: {
  source: ToolSourcePreview;
  index: number;
  selectedCitationId: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}) {
  return (
    <div className="flex min-w-0 items-start gap-2 rounded-lg bg-card p-2 text-xs">
      <div className="min-w-0 flex-1">
        {source.documentLabel ? (
          <p className="mb-0.5 truncate font-medium text-muted-foreground">
            {source.documentLabel}
          </p>
        ) : null}
        <p className="break-words text-foreground/80">
          {source.preview ?? "Source preview unavailable."}
        </p>
      </div>
      {source.target ? (
        <SourceMarker
          index={index}
          target={source.target}
          selected={selectedCitationId === source.target.id}
          onCitationClick={onCitationClick}
        />
      ) : null}
    </div>
  );
}

function SourceMarker({
  index,
  target,
  selected,
  onCitationClick,
}: {
  index: number;
  target: CitationTarget;
  selected: boolean;
  onCitationClick?: (target: CitationTarget) => void;
}) {
  return (
    <CitationButton
      selected={selected}
      target={target.kind === "external-source" ? undefined : target}
      onClick={() => onCitationClick?.(target)}
    >
      Source {index + 1}
    </CitationButton>
  );
}

function documentStatusLabel(status: string): string {
  switch (status) {
    case "fully_indexed":
      return "Indexed";
    case "ocr_markdown_no_rag_chunks":
      return "Text ready";
    default:
      return "Text unavailable";
  }
}

function externalSourceLabel(
  source: "nlab" | "stacks" | "wikipedia" | "arxiv",
): string {
  if (source === "nlab") return "nLab";
  if (source === "wikipedia") return "Wikipedia";
  if (source === "arxiv") return "arXiv";
  return "Stacks Project";
}

function externalSourceStatusLabel(
  status: "success" | "no_results" | "error",
): string {
  if (status === "no_results") return "no results";
  if (status === "error") return "search unavailable";
  return "results available";
}
