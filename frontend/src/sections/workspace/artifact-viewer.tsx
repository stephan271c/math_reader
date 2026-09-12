"use client";

import { X } from "lucide-react";
import { useMemo } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useProjectArtifact } from "@/hooks/use-project-artifacts";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";
import { annotateMarkdownWithCitations } from "@/sections/chat/citations/markdown";
import {
  citationTargetsFromMessageParts,
  highlightGeometryForCitationTarget,
  type CitationTarget,
} from "@/sections/chat/citations/targets";
import { useStatementCitationTargetHydration } from "@/sections/chat/citations/statement-citation-target-hydration";
import { CitationPreviewPopoverProvider } from "@/sections/chat/citations/citation-preview-popover-provider";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  useWorkspaceArtifact,
  type WorkspaceArtifactSelection,
} from "./workspace-artifact-context";

export function ArtifactViewer({
  selection,
}: {
  selection: WorkspaceArtifactSelection;
}) {
  const { apiUrl } = useWorkspaceScope();
  const { showPdf } = useWorkspaceArtifact();
  const query = useProjectArtifact(
    apiUrl,
    selection.projectId,
    selection.artifactId,
  );
  const { highlightBackendDocumentRegions, reserveDocumentHighlightFocus } =
    usePdfViewerHighlights();
  const hydrateCitation = useStatementCitationTargetHydration(apiUrl);
  const citationTargets = useMemo(
    () =>
      citationTargetsFromMessageParts(
        query.data?.citation_parts ?? [],
        selection.artifactId,
      ),
    [query.data?.citation_parts, selection.artifactId],
  );
  const markdown = useMemo(
    () =>
      annotateMarkdownWithCitations(query.data?.content ?? "", citationTargets)
        .markdown,
    [citationTargets, query.data?.content],
  );
  const openCitation = (target: CitationTarget) => {
    if (target.kind === "external-source") return;
    const focusReservation = reserveDocumentHighlightFocus();
    void (async () => {
      try {
        const hydrated = await hydrateCitation(target);
        if (
          !focusReservation.isCurrent() ||
          hydrated.kind === "external-source"
        )
          return;
        const geometry = highlightGeometryForCitationTarget(hydrated);
        await highlightBackendDocumentRegions(
          hydrated.documentId,
          geometry.regions,
          {
            focusReservation,
            pageIndices: geometry.pageIndices,
            navigationPageIndices: [...hydrated.pageIndices],
            navigationRegions: [...hydrated.regions],
          },
        );
      } catch (error) {
        if (focusReservation.isCurrent())
          toast.error("Unable to load citation highlight.", {
            description:
              error instanceof Error ? error.message : "Please try again.",
          });
      }
    })();
  };

  return (
    <section
      aria-label="Markdown artifact"
      data-testid="artifact-viewer"
      className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden rounded-b-[28px] border border-border bg-card"
    >
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-border px-5 py-3">
        <div className="min-w-0">
          <h2 className="truncate text-base font-semibold">
            {query.data?.title ?? "Artifact"}
          </h2>
          {query.data ? (
            <p className="truncate text-xs text-muted-foreground">
              {query.data.filename}
            </p>
          ) : null}
        </div>
        <Button
          variant="ghost"
          size="icon"
          aria-label="Close artifact"
          onClick={showPdf}
        >
          <X className="size-4" />
        </Button>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto p-6">
        {query.isPending ? (
          <p role="status" className="text-sm text-muted-foreground">
            Loading artifact…
          </p>
        ) : null}
        {query.isError ? (
          <div role="alert" className="text-sm text-destructive">
            <p>Could not load this artifact.</p>
            <Button
              variant="outline"
              className="mt-3"
              onClick={() => void query.refetch()}
            >
              Try again
            </Button>
          </div>
        ) : null}
        {query.data ? (
          <CitationPreviewPopoverProvider>
            <MarkdownText
              citationTargets={citationTargets}
              onCitationClick={openCitation}
            >
              {markdown}
            </MarkdownText>
          </CitationPreviewPopoverProvider>
        ) : null}
      </div>
    </section>
  );
}
