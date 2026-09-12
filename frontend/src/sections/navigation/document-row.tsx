"use client";

import { useId, useRef, useState, type ReactNode } from "react";
import { AlertCircle, Clock3, Loader2, TriangleAlert, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { HoverScrollText } from "@/components/ui/hover-scroll-text";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { DocumentActionMenu } from "./document-action-menu";
import type { DocumentRowStatus } from "./document-row-status";

interface RowAction {
  label: string;
  onClick: () => void;
}

export function DocumentRow({
  active = false,
  actionsDisabled = false,
  children,
  closeAction,
  openAction,
  removeAction,
  status,
  title,
}: {
  active?: boolean;
  actionsDisabled?: boolean;
  children?: ReactNode;
  closeAction?: RowAction;
  openAction?: RowAction;
  removeAction?: RowAction;
  status: DocumentRowStatus;
  title: string;
}) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const headingId = useId();
  const menuTriggerRef = useRef<HTMLButtonElement>(null);
  const statusTriggerRef = useRef<HTMLButtonElement>(null);
  const openedFromMenu = useRef(false);
  const interactedOutside = useRef(false);
  const StatusIcon =
    status.tone === "progress"
      ? Loader2
      : status.tone === "error"
        ? AlertCircle
        : status.tone === "warning"
          ? TriangleAlert
          : Clock3;

  return (
    <Popover open={detailsOpen} onOpenChange={setDetailsOpen}>
      <PopoverAnchor asChild>
        <div
          role="group"
          aria-label={`Document: ${title}`}
          data-document-row
          data-hover-scroll
          className={cn(
            "group flex min-h-9 min-w-0 items-center gap-1 rounded-lg pl-3 pr-0.5 text-sm transition-colors [@media(pointer:coarse)]:min-h-11",
            active
              ? "bg-brand/12 dark:bg-brand/8"
              : "hover:bg-brand/10 dark:hover:bg-accent",
          )}
        >
          {openAction ? (
            <button
              type="button"
              aria-current={active ? "true" : undefined}
              aria-label={openAction.label}
              className="min-h-9 min-w-0 flex-1 rounded text-left font-medium focus-visible:outline-2 focus-visible:outline-brand [@media(pointer:coarse)]:min-h-11"
              onClick={openAction.onClick}
            >
              <HoverScrollText>{title}</HoverScrollText>
            </button>
          ) : (
            <span className="min-w-0 flex-1 truncate font-medium">{title}</span>
          )}
          <span className="sr-only" role="status">
            {status.label}
          </span>
          {status.tone !== "ready" ? (
            <PopoverTrigger asChild>
              <button
                ref={statusTriggerRef}
                type="button"
                aria-label={`Processing details for ${title}: ${status.label}`}
                title={status.description}
                onClick={() => {
                  openedFromMenu.current = false;
                }}
                className={cn(
                  "flex h-8 shrink-0 items-center gap-1 rounded-md px-1.5 text-xs hover:bg-accent focus-visible:outline-2 focus-visible:outline-brand [@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:min-w-11",
                  status.tone === "error"
                    ? "text-rose-600 dark:text-rose-400"
                    : status.tone === "warning"
                      ? "text-amber-700 dark:text-amber-400"
                      : "text-muted-foreground",
                )}
              >
                <StatusIcon
                  aria-hidden="true"
                  className={cn(
                    "size-3.5 shrink-0",
                    status.tone === "progress" && "motion-safe:animate-spin",
                  )}
                />
                <span>{status.label}</span>
              </button>
            </PopoverTrigger>
          ) : null}
          <DocumentActionMenu
            triggerRef={menuTriggerRef}
            closeAction={closeAction}
            disabled={actionsDisabled}
            documentTitle={title}
            removeAction={removeAction}
            detailsAction={{
              label: "Processing details",
              onClick: () => {
                openedFromMenu.current = true;
                setDetailsOpen(true);
              },
            }}
          />
        </div>
      </PopoverAnchor>
      <PopoverContent
        side="right"
        align="start"
        sideOffset={8}
        collisionPadding={12}
        aria-labelledby={headingId}
        className="w-80 max-w-[calc(100vw-1.5rem)] max-h-[var(--radix-popover-content-available-height)] overflow-y-auto p-4"
        onInteractOutside={() => {
          interactedOutside.current = true;
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          if (interactedOutside.current) {
            interactedOutside.current = false;
            return;
          }
          const trigger = openedFromMenu.current
            ? menuTriggerRef.current
            : (statusTriggerRef.current ?? menuTriggerRef.current);
          trigger?.focus();
        }}
      >
        <div className="mb-3 flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-xs text-muted-foreground">Processing details</p>
            <h4 id={headingId} className="break-words text-sm font-semibold">
              {title}
            </h4>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-7 shrink-0"
            aria-label="Close processing details"
            onClick={() => setDetailsOpen(false)}
          >
            <X className="size-4" />
          </Button>
        </div>
        <p className="mb-3 text-sm text-muted-foreground">
          {status.description}
        </p>
        {children}
      </PopoverContent>
    </Popover>
  );
}
