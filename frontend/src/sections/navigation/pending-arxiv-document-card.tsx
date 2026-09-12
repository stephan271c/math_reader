"use client";

import { DocumentRow } from "./document-row";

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
    <DocumentRow
      title={title}
      status={{
        tone: "progress",
        label: "Importing",
        description: "Fetching the paper from arXiv…",
      }}
    />
  );
}
