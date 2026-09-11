"use client";

import { FileText, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { useWorkspaceArtifact } from "./workspace-artifact-context";

export function OpenDocumentTabs() {
  const { projectDocuments } = useWorkspaceScope();
  const { viewerState, viewerIdentity, activateDocument, closeDocument } =
    usePdfViewerDocument();
  const { openArtifacts, selectedArtifact, openArtifact, closeArtifact } =
    useWorkspaceArtifact();
  const titles = new Map(
    projectDocuments.map((document) => [document.id, document.title]),
  );
  const tabs = [
    ...viewerState.openDocumentIds.map((id) => {
      const backendId = viewerIdentity.backendDocumentIdForViewerId(id);
      return {
        key: `pdf:${id}`,
        title:
          (backendId ? titles.get(backendId) : undefined) ??
          viewerState.documents[id].name ??
          "Document",
        isArtifact: false,
        active:
          selectedArtifact === null && viewerState.activeDocumentId === id,
        activate: () => activateDocument(id),
        close: () => {
          const lastArtifact = openArtifacts.at(-1);
          if (
            selectedArtifact === null &&
            viewerState.openDocumentIds.length === 1 &&
            lastArtifact
          ) {
            openArtifact(lastArtifact);
          }
          void closeDocument(id);
        },
      };
    }),
    ...openArtifacts.map((artifact) => ({
      key: `artifact:${artifact.artifactId}`,
      title: artifact.filename,
      isArtifact: true,
      active: selectedArtifact?.artifactId === artifact.artifactId,
      activate: () => openArtifact(artifact),
      close: () => closeArtifact(artifact.artifactId),
    })),
  ];
  if (tabs.length === 0) return null;

  return (
    <nav
      aria-label="Open documents"
      className="flex shrink-0 overflow-x-auto pr-1 pt-0.5"
    >
      {tabs.map(({ key, title, isArtifact, active, activate, close }) => {
        return (
          <div
            key={key}
            className={cn(
              "relative -ml-px flex min-w-0 shrink-0 items-center rounded-t-[3px] border-x border-t transition-colors first:ml-0",
              active
                ? "z-10 border-brand/70 bg-brand/10 text-foreground"
                : "border-muted-foreground/40 bg-background text-muted-foreground hover:border-muted-foreground/70 hover:bg-muted",
            )}
          >
            <button
              type="button"
              aria-current={active ? "page" : undefined}
              title={title}
              className="flex min-w-0 max-w-64 items-center gap-1.5 rounded-[2px] px-2 py-1 text-sm focus-visible:outline-2 focus-visible:outline-brand"
              onClick={activate}
            >
              {isArtifact ? (
                <FileText aria-hidden="true" className="size-3.5 shrink-0" />
              ) : null}
              <span className="truncate">{title}</span>
            </button>
            <button
              type="button"
              aria-label={`Close ${title}`}
              className="rounded-[2px] p-1.5 hover:bg-muted focus-visible:outline-2 focus-visible:outline-brand"
              onClick={close}
            >
              <X className="size-3.5" />
            </button>
          </div>
        );
      })}
    </nav>
  );
}
