"use client";

import { InfiniteScrollArea } from "@/components/ui/infinite-scroll-area";
import { Button } from "@/components/ui/button";
import { HoverScrollText } from "@/components/ui/hover-scroll-text";
import { useProjectArtifacts } from "@/hooks/use-project-artifacts";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import { cn } from "@/lib/utils";

export function ProjectArtifactList({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  const query = useProjectArtifacts(apiUrl, projectId);
  const { selectedArtifact, openArtifact } = useWorkspaceArtifact();

  return (
    <InfiniteScrollArea
      key={projectId}
      aria-label="Artifact documents"
      data-testid="project-artifacts-scroll"
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-3"
      hasMore={query.hasNextPage}
      isFetchingMore={query.isFetching}
      itemCount={query.artifacts.length}
      loadMore={query.loadMore}
      errorMessage={
        query.isFetchNextPageError
          ? "Could not load more artifacts. Try again."
          : null
      }
      loadingLabel="Loading artifacts…"
      loadMoreLabel="Load more artifacts"
    >
      {query.isPending ? (
        <p role="status" className="text-sm text-muted-foreground">
          Loading artifacts…
        </p>
      ) : null}
      {query.isError && !query.isFetchNextPageError ? (
        <div role="alert" className="text-sm text-destructive">
          <p>Could not load artifacts.</p>
          <Button
            variant="outline"
            className="mt-3"
            onClick={() => void query.refetch()}
          >
            Try again
          </Button>
        </div>
      ) : null}
      {!query.isPending && !query.isError && query.artifacts.length === 0 ? (
        <p className="rounded-2xl border border-dashed border-border bg-card px-4 py-5 text-sm text-muted-foreground">
          No artifacts in this project yet.
        </p>
      ) : null}
      <div className="flex flex-col">
        {query.artifacts.map((artifact) => {
          const active =
            selectedArtifact?.projectId === projectId &&
            selectedArtifact.artifactId === artifact.id;
          return (
            <button
              key={artifact.id}
              type="button"
              aria-label={`Open ${artifact.title}`}
              title={artifact.filename}
              data-hover-scroll
              aria-current={active ? "true" : undefined}
              className={cn(
                "flex min-h-9 min-w-0 items-center gap-2 rounded-lg px-3 text-left text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-brand [@media(pointer:coarse)]:min-h-11",
                active
                  ? "bg-brand/12 dark:bg-brand/8"
                  : "hover:bg-brand/10 dark:hover:bg-accent",
              )}
              onClick={() =>
                openArtifact({
                  projectId,
                  artifactId: artifact.id,
                  filename: artifact.filename,
                })
              }
            >
              <HoverScrollText className="flex-1">
                {artifact.title}
              </HoverScrollText>
              <span className="shrink-0 text-xs font-normal text-muted-foreground">
                MD
              </span>
            </button>
          );
        })}
      </div>
    </InfiniteScrollArea>
  );
}
