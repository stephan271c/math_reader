"use client";

import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { usePdfViewerDocument } from "./pdf-viewer-document-context";

export function OpenDocumentTabs() {
  const { projectDocuments } = useWorkspaceScope();
  const { viewerState, viewerIdentity, activateDocument, closeDocument } =
    usePdfViewerDocument();
  const titles = new Map(
    projectDocuments.map((document) => [document.id, document.title]),
  );
  if (viewerState.openDocumentIds.length === 0) return null;

  return (
    <nav
      aria-label="Open documents"
      className="flex shrink-0 overflow-x-auto pr-1 pt-0.5"
    >
      {viewerState.openDocumentIds.map((id) => {
        const backendId = viewerIdentity.backendDocumentIdForViewerId(id);
        const title =
          (backendId ? titles.get(backendId) : undefined) ??
          viewerState.documents[id].name ??
          "Document";
        const active = viewerState.activeDocumentId === id;
        return (
          <div
            key={id}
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
              className="max-w-64 truncate rounded-[2px] px-2 py-1 text-sm focus-visible:outline-2 focus-visible:outline-brand"
              onClick={() => activateDocument(id)}
            >
              {title}
            </button>
            <button
              type="button"
              aria-label={`Close ${title}`}
              className="rounded-[2px] p-1.5 hover:bg-muted focus-visible:outline-2 focus-visible:outline-brand"
              onClick={() => void closeDocument(id)}
            >
              <X className="size-3.5" />
            </button>
          </div>
        );
      })}
    </nav>
  );
}
