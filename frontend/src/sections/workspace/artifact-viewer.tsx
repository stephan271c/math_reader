"use client";

import { useEffect, useMemo } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useProjectArtifact } from "@/hooks/use-project-artifacts";
import { TextAnnotationSource } from "@/sections/chat/annotations/chat-annotations";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";
import { CitationIndex } from "@/sections/chat/citations/citation-index";
import { annotateMarkdownWithCitationIndexForProjection } from "@/sections/chat/citations/markdown-internal";
import {
  citationExclusionsFromMessageParts,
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
  active,
}: {
  selection: WorkspaceArtifactSelection;
  active: boolean;
}) {
  const { apiUrl } = useWorkspaceScope();
  const query = useProjectArtifact(
    apiUrl,
    selection.projectId,
    selection.artifactId,
  );
  const { closeArtifact } = useWorkspaceArtifact();
  useEffect(() => {
    if (query.data === null) closeArtifact(selection.artifactId);
  }, [closeArtifact, query.data, selection.artifactId]);
  const { highlightBackendDocumentRegions, reserveDocumentHighlightFocus } =
    usePdfViewerHighlights();
  const hydrateCitation = useStatementCitationTargetHydration(apiUrl);
  const { citationTargets, markdown } = useMemo(() => {
    const parts = query.data?.citation_parts ?? [];
    const citationIndex = new CitationIndex(
      citationTargetsFromMessageParts(parts, selection.artifactId),
      citationExclusionsFromMessageParts(parts),
    );
    return {
      citationTargets: citationIndex.targets,
      markdown: annotateMarkdownWithCitationIndexForProjection(
        query.data?.content ?? "",
        citationIndex,
      ).annotation.markdown,
    };
  }, [query.data?.citation_parts, query.data?.content, selection.artifactId]);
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

  if (query.data === null) return null;

  return (
    <section
      aria-label="Markdown artifact"
      data-testid="artifact-viewer"
      className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden"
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
      </header>
      <div
        data-artifact-viewport
        className="min-h-0 flex-1 overflow-y-auto p-6"
      >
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
            <TextAnnotationSource
              key={`${query.data.id}:${query.data.updated_at}`}
              identity={{
                source_role: "artifact",
                source_artifact_id: query.data.id,
                source_filename: query.data.filename,
                source_updated_at: query.data.updated_at,
              }}
              bodyIndex={0}
              eligible
              visible={active}
            >
              <MarkdownText
                citationTargets={citationTargets}
                onCitationClick={openCitation}
              >
                {markdown}
              </MarkdownText>
            </TextAnnotationSource>
          </CitationPreviewPopoverProvider>
        ) : null}
      </div>
    </section>
  );
}
