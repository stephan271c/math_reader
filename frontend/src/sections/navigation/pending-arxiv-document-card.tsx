"use client";

import { Loader2 } from "lucide-react";

import type { PendingArxivImport } from "./use-import-arxiv-document";

function pendingArxivTitle(identifier: string): string {
  const match = identifier
    .trim()
    .match(
      /(?:^|\/)([a-z-]+\/\d{7}(?:v\d+)?|\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?(?:[?#].*)?$/i,
    );
  return match?.[1] ? `arXiv ${match[1]}` : "arXiv paper";
}

interface PendingArxivDocumentCardProps {
  pendingImport: PendingArxivImport;
}

export function PendingArxivDocumentCard({
  pendingImport,
}: PendingArxivDocumentCardProps) {
  const title = pendingArxivTitle(pendingImport.arxivIdentifier);

  return (
    <div
      aria-label={`Document: ${title}`}
      className="rounded-2xl border border-border bg-card p-4 shadow-sm"
      role="group"
    >
      <div className="flex items-start gap-3">
        <Loader2
          aria-hidden="true"
          className="mt-0.5 size-4 shrink-0 animate-spin text-brand"
        />
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-foreground">
            {title}
          </p>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-muted-foreground">
            Processing
          </p>
          <p className="mt-2 text-xs text-muted-foreground">
            Fetching the paper from arXiv…
          </p>
        </div>
      </div>
    </div>
  );
}
