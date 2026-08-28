"use client";

import type { KeyboardEvent } from "react";

import type { ExternalSourceCitationTarget } from "@/sections/chat/citations/targets";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";

export function ExternalSourcePreviewBody({
  onForwardTabExit,
  target,
}: {
  onForwardTabExit: () => boolean;
  target: ExternalSourceCitationTarget;
}) {
  const entry = target.entry;
  return (
    <div
      aria-label={`${entry.title} preview content`}
      className="max-h-80 overflow-y-auto pr-1 focus-visible:rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      onKeyDown={(event: KeyboardEvent<HTMLDivElement>) => {
        if (event.key !== "Tab" || event.shiftKey || !onForwardTabExit())
          return;
        event.preventDefault();
        event.stopPropagation();
      }}
      role="region"
      tabIndex={0}
    >
      <MarkdownText
        className="text-sm [&_h1]:mb-3 [&_h1]:text-lg [&_h2]:mb-2 [&_h2]:mt-4 [&_h2]:text-base [&_h3]:mb-2 [&_h3]:mt-3 [&_h3]:text-sm [&_p]:my-2"
        presentation="external-source-preview"
        suppressLinksAndImages
      >
        {entry.previewMarkdown}
      </MarkdownText>
    </div>
  );
}
