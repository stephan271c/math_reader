"use client";

import { Button } from "@/components/ui/button";
import { formatSelectionPages } from "@/lib/chat/scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";
import { X } from "lucide-react";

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
      aria-label={`Selection: ${displayedSelection.text}`}
      className="relative w-full min-w-0 max-w-full rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-4 py-2.5 text-sm text-slate-700 shadow-sm"
      role="group"
    >
      <div className="min-w-0 pr-7">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#2F6868]">
          Selection
        </p>
        <div className="mt-1 line-clamp-2 min-w-0 text-sm leading-5 text-slate-700">
          <MarkdownText
            suppressLinksAndImages
            className="text-sm leading-5 [&_blockquote]:my-1 [&_blockquote]:pl-3 [&_h1]:my-1 [&_h1]:text-base [&_h2]:my-1 [&_h2]:text-base [&_h3]:my-1 [&_h3]:text-base [&_h4]:my-1 [&_h4]:text-sm [&_li]:mt-0 [&_ol]:my-1 [&_ol]:ml-4 [&_p]:my-0 [&_p]:leading-5 [&_pre]:my-1 [&_table]:my-1 [&_ul]:my-1 [&_ul]:ml-4"
          >
            {displayedSelection.text}
          </MarkdownText>
        </div>
        <p className="mt-1.5 break-words text-xs leading-4 text-slate-500">
          {props.title}, {formatSelectionPages(displayedSelection.pages)}
        </p>
      </div>

      <Button
        type="button"
        variant="ghost"
        size="icon"
        aria-label="Clear selection"
        className="absolute right-2 top-2 size-7 text-slate-500 hover:text-slate-900"
        onClick={props.onClear}
      >
        <X aria-hidden="true" />
      </Button>
    </div>
  );
}
