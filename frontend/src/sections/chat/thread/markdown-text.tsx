"use client";

import { lazy, memo, Suspense } from "react";

import type { CitationTarget } from "@/sections/chat/citations/targets";
import { cn } from "@/lib/utils";

export interface MarkdownTextProps {
  children: string;
  className?: string;
  citationTargets?: CitationTarget[];
  presentation?: "default" | "citation-preview";
  suppressLinksAndImages?: boolean;
  selectedCitationId?: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}

const LazyMarkdownTextImpl = lazy(async () => {
  const { MarkdownTextImpl } = await import("./markdown-text-impl");
  return { default: MarkdownTextImpl };
});

function MarkdownTextFallback({ children, className }: MarkdownTextProps) {
  return (
    <div
      data-annotation-loading
      className={cn(
        "min-w-0 max-w-full whitespace-pre-wrap break-words",
        className,
      )}
    >
      {children}
    </div>
  );
}

export const MarkdownText = memo(function MarkdownText(
  props: MarkdownTextProps,
) {
  return (
    <Suspense fallback={<MarkdownTextFallback {...props} />}>
      <LazyMarkdownTextImpl {...props} />
    </Suspense>
  );
});
