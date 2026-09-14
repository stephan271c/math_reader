"use client";

import { InfiniteScrollArea } from "@/components/ui/infinite-scroll-area";
import { Button } from "@/components/ui/button";
import { HoverScrollText } from "@/components/ui/hover-scroll-text";
import { useProjectArtifacts } from "@/hooks/use-project-artifacts";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import { cn } from "@/lib/utils";
import { RenameProjectInlineForm } from "./project-management-controls";
import { ArtifactActionMenu } from "./artifact-action-menu";
import { ArtifactRemoveDialog } from "./artifact-remove-dialog";
import { useProjectArtifactActions } from "./project-artifact-actions";

export function ProjectArtifactList({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  const query = useProjectArtifacts(apiUrl, projectId);
  const { closeArtifact, selectedArtifact, openArtifact } =
    useWorkspaceArtifact();
  const actions = useProjectArtifactActions({
    apiUrl,
    onRemoved: closeArtifact,
    projectId,
  });

  return (
    <>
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
            const renaming = actions.renamingArtifactId === artifact.id;
            return (
              <div
                key={artifact.id}
                role="group"
                aria-label={`Artifact: ${artifact.title}`}
                data-artifact-row
                data-hover-scroll
                className={cn(
                  "group flex min-h-9 min-w-0 items-center gap-1 rounded-lg pl-3 pr-0.5 text-sm transition-colors [@media(pointer:coarse)]:min-h-11",
                  active
                    ? "bg-brand/12 dark:bg-brand/8"
                    : "hover:bg-brand/10 dark:hover:bg-accent",
                )}
              >
                {renaming ? (
                  <RenameProjectInlineForm
                    ariaLabel={`Rename artifact ${artifact.title}`}
                    inputClassName="h-9 rounded-lg bg-card pr-9 text-sm"
                    name={actions.renameTitle}
                    pending={actions.renamePending}
                    onCancel={actions.cancelRename}
                    onNameChange={actions.setRenameTitle}
                    onSubmit={() => actions.submitRename(artifact)}
                  />
                ) : (
                  <>
                    <button
                      type="button"
                      aria-label={`Open ${artifact.title}`}
                      title={artifact.filename}
                      aria-current={active ? "true" : undefined}
                      className="flex min-h-9 min-w-0 flex-1 items-center gap-2 rounded text-left font-medium focus-visible:outline-2 focus-visible:outline-brand [@media(pointer:coarse)]:min-h-11"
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
                    <ArtifactActionMenu
                      artifactTitle={artifact.title}
                      disabled={actions.renamePending || actions.removePending}
                      onRemove={() => actions.requestRemoval(artifact)}
                      onRename={() => actions.startRename(artifact)}
                    />
                  </>
                )}
              </div>
            );
          })}
        </div>
      </InfiniteScrollArea>

      <ArtifactRemoveDialog
        artifact={actions.pendingRemoval}
        removing={actions.removePending}
        onConfirm={actions.confirmRemoval}
        onOpenChange={(open) => {
          if (!open) actions.dismissRemoval();
        }}
      />
    </>
  );
}
