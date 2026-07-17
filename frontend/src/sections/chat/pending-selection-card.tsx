"use client";

import { Button } from "@/components/ui/button";
import { formatSelectionPages } from "@/lib/chat/scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";

interface PendingSelectionCardProps {
  entry: PendingSelectionEntry;
  title: string;
  onClear: () => void;
}

export function PendingSelectionCard(props: PendingSelectionCardProps) {
  const displayedSelection =
    props.entry.status === "ready"
      ? props.entry.selection
      : props.entry.rawSelection;
  return (
    <div
      aria-label={`${
        props.entry.status === "resolving"
          ? "Resolving selection"
          : "Pending selection"
      }: ${displayedSelection.text}`}
      className="w-full min-w-0 max-w-full rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-4 py-3 text-sm text-slate-700 shadow-sm"
      role="group"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#2F6868]">
            {props.entry.status === "resolving"
              ? "Resolving selection"
              : "Pending selection"}
          </p>
          <div className="mt-1 line-clamp-3 min-w-0 text-sm leading-6 text-slate-700">
            <MarkdownText
              suppressLinksAndImages
              className="text-sm leading-6 [&_blockquote]:my-1 [&_blockquote]:pl-3 [&_h1]:my-1 [&_h1]:text-base [&_h2]:my-1 [&_h2]:text-base [&_h3]:my-1 [&_h3]:text-base [&_h4]:my-1 [&_h4]:text-sm [&_li]:mt-0 [&_ol]:my-1 [&_ol]:ml-4 [&_p]:my-0 [&_p]:leading-6 [&_pre]:my-1 [&_table]:my-1 [&_ul]:my-1 [&_ul]:ml-4"
            >
              {displayedSelection.text}
            </MarkdownText>
          </div>
          <p className="mt-2 break-words text-xs text-slate-500">
            {props.title}, {formatSelectionPages(displayedSelection.pages)}.{" "}
            {props.entry.status === "resolving"
              ? "Preparing context…"
              : "This selection will be sent with your next message."}
          </p>
        </div>

        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="shrink-0 text-slate-500 hover:text-slate-900"
          onClick={props.onClear}
        >
          Clear
        </Button>
      </div>
    </div>
  );
}
