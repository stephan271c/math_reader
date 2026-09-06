"use client";

import { FileText, MessageSquare, Pencil, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";

export interface AttachmentReviewEntry {
  id: string;
  selectedText: string;
  comment?: string | null;
  sourceLabel?: string;
  onEdit?: () => void;
  onDelete?: () => void;
  disabled?: boolean;
}

export function AttachmentReviewBadge({
  kind,
  entries,
  compact = false,
}: {
  kind: "pdf" | "chat";
  entries: readonly AttachmentReviewEntry[];
  compact?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const suppressFocusOpen = useRef(false);
  const editing = useRef(false);
  const id = useId();
  const cancelClose = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
  };
  const delayedClose = () => {
    cancelClose();
    timer.current = setTimeout(() => {
      if (
        contentRef.current?.contains(document.activeElement) ||
        triggerRef.current === document.activeElement
      )
        return;
      setOpen(false);
    }, 160);
  };
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );
  if (!entries.length) return null;
  const label = `${entries.length} ${kind === "pdf" ? (entries.length === 1 ? "selection" : "selections") : entries.length === 1 ? "chat annotation" : "chat annotations"}`;
  const Icon = kind === "pdf" ? FileText : MessageSquare;
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (!next) suppressFocusOpen.current = true;
        setOpen(next);
      }}
    >
      <PopoverTrigger asChild>
        <button
          ref={triggerRef}
          type="button"
          aria-label={label}
          aria-expanded={open}
          aria-controls={id}
          className={`inline-flex max-w-full items-center gap-1.5 rounded-full border border-border bg-muted/60 text-muted-foreground hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${compact ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-1 text-xs"}`}
          onPointerEnter={() => {
            cancelClose();
            setOpen(true);
          }}
          onPointerLeave={delayedClose}
          onFocus={() => {
            cancelClose();
            if (suppressFocusOpen.current) {
              suppressFocusOpen.current = false;
              return;
            }
            setOpen(true);
          }}
          onClick={(event) => {
            // A pointer click after hover must keep the already-open review visible.
            event.preventDefault();
            cancelClose();
            setOpen(true);
          }}
          onBlur={delayedClose}
        >
          <Icon className="size-3.5" />
          {label}
        </button>
      </PopoverTrigger>
      <PopoverContent
        ref={contentRef}
        id={id}
        aria-label={`${label} review`}
        side="top"
        align="start"
        sideOffset={8}
        className="w-[min(420px,calc(100vw-24px))] overflow-hidden p-0"
        onOpenAutoFocus={(event) => event.preventDefault()}
        onCloseAutoFocus={(event) => {
          if (editing.current) {
            editing.current = false;
            event.preventDefault();
          } else suppressFocusOpen.current = true;
        }}
        onPointerEnter={cancelClose}
        onPointerLeave={delayedClose}
        onFocusCapture={cancelClose}
        onBlurCapture={delayedClose}
      >
        <div className="border-b border-border px-3 py-2 text-xs font-medium">
          {label}
        </div>
        <ol className="max-h-[min(420px,50vh)] overflow-y-auto overscroll-contain p-1">
          {entries.map((entry, index) => (
            <li
              key={entry.id}
              tabIndex={entry.onEdit || entry.onDelete ? 0 : undefined}
              className="group relative rounded-md p-3 text-xs outline-none hover:bg-muted/40 focus:bg-muted/40 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
            >
              <div className="mb-2 flex min-h-5 items-center gap-2 pr-14 text-muted-foreground">
                <span className="inline-flex size-5 shrink-0 items-center justify-center rounded-full bg-muted font-medium">
                  {index + 1}
                </span>
                {entry.sourceLabel ? (
                  <span className="min-w-0 break-words">
                    {entry.sourceLabel}
                  </span>
                ) : null}
              </div>
              {entry.onEdit || entry.onDelete ? (
                <div className="absolute right-2 top-2 flex gap-1 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100">
                  {entry.onEdit ? (
                    <button
                      type="button"
                      disabled={entry.disabled}
                      aria-label={`Edit ${kind === "pdf" ? "selection" : "chat annotation"} ${index + 1} comment`}
                      className="rounded p-1.5 hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-40"
                      onClick={() => {
                        editing.current = true;
                        setOpen(false);
                        entry.onEdit?.();
                      }}
                    >
                      <Pencil className="size-3.5" />
                    </button>
                  ) : null}
                  {entry.onDelete ? (
                    <button
                      type="button"
                      disabled={entry.disabled}
                      aria-label={`Delete ${kind === "pdf" ? "selection" : "chat annotation"} ${index + 1}`}
                      className="rounded p-1.5 hover:bg-muted hover:text-destructive focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-40"
                      onClick={() => {
                        entry.onDelete?.();
                        if (entries.length === 1) {
                          setOpen(false);
                          requestAnimationFrame(() =>
                            document
                              .querySelector<HTMLTextAreaElement>(
                                "[data-chat-composer] textarea",
                              )
                              ?.focus({ preventScroll: true }),
                          );
                        } else
                          triggerRef.current?.focus({ preventScroll: true });
                      }}
                    >
                      <X className="size-3.5" />
                    </button>
                  ) : null}
                </div>
              ) : null}
              <dl className="space-y-1.5 [overflow-wrap:anywhere]">
                <dt className="font-medium text-muted-foreground">
                  Selected text
                </dt>
                <dd className="whitespace-pre-wrap text-foreground">
                  {entry.selectedText}
                </dd>
                <dt className="pt-1 font-medium text-muted-foreground">
                  User comment
                </dt>
                <dd
                  className={`whitespace-pre-wrap ${entry.comment ? "text-foreground" : "text-muted-foreground"}`}
                >
                  {entry.comment || "No comment"}
                </dd>
              </dl>
            </li>
          ))}
        </ol>
      </PopoverContent>
    </Popover>
  );
}
