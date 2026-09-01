"use client";

import { useCallback, useEffect, useId, useRef, type ReactNode } from "react";

import {
  Popover,
  PopoverAnchor,
  PopoverContent,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import {
  remainsInsideCitationPreviewRegion,
  useCitationPreviewPopover,
} from "@/sections/chat/citations/citation-preview-popover";
import type {
  ChunkCitationTarget,
  ReadCitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import { MarkdownText } from "@/sections/chat/thread/markdown-text";

type DocumentCitationTarget =
  ChunkCitationTarget | ReadCitationTarget | StatementCitationTarget;

export function CitationButton({
  children,
  className,
  selected,
  target,
  onClick,
}: {
  children: ReactNode;
  className?: string;
  selected?: boolean;
  target?: DocumentCitationTarget;
  onClick?: () => void;
}) {
  const controller = useCitationPreviewPopover();
  const cancelInstance = controller?.cancelInstance;
  const reactId = useId();
  const markerRef = useRef<HTMLButtonElement>(null);
  const instanceId = `document-citation-${reactId.replaceAll(":", "")}`;
  const contentId = `${instanceId}-preview`;
  const previewText = target?.snippet?.trim();
  const open = Boolean(
    previewText && controller?.activeInstanceId === instanceId,
  );
  const close = useCallback(() => {
    controller?.close(instanceId);
  }, [controller, instanceId]);

  useEffect(
    () => () => cancelInstance?.(instanceId),
    [cancelInstance, instanceId],
  );

  const button = (
    <button
      type="button"
      aria-describedby={open ? contentId : undefined}
      aria-label={target?.kind === "statement" ? target.label : undefined}
      aria-pressed={Boolean(selected)}
      className={cn(
        "inline-flex h-5 min-w-5 items-center justify-center rounded border px-1 text-[11px] font-semibold leading-none transition-colors",
        selected
          ? "border-amber-600 bg-amber-500 text-white dark:border-amber-400 dark:bg-amber-500 dark:text-amber-950"
          : "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200 dark:hover:bg-amber-900/60",
        className,
      )}
      data-citation-preview-region={instanceId}
      ref={markerRef}
      onBlur={(event) => {
        if (!remainsInsideCitationPreviewRegion(event, instanceId)) {
          controller?.scheduleHide(instanceId);
        }
      }}
      onFocus={() => {
        if (target && previewText) controller?.focus(instanceId);
      }}
      onClick={onClick}
      onPointerEnter={() => {
        if (target && previewText) controller?.scheduleShow(instanceId);
      }}
      onPointerLeave={() => controller?.scheduleHide(instanceId)}
    >
      {children}
    </button>
  );

  if (!controller || !target || !previewText) return button;
  const documentTitle = target.documentTitle?.trim();
  return (
    <Popover open={open} onOpenChange={(nextOpen) => !nextOpen && close()}>
      <PopoverAnchor asChild>{button}</PopoverAnchor>
      <PopoverContent
        id={contentId}
        role="tooltip"
        align="start"
        className="w-[min(36rem,calc(100vw-2rem))] p-3"
        data-citation-preview-region={instanceId}
        onBlurCapture={(event) => {
          if (!remainsInsideCitationPreviewRegion(event, instanceId)) {
            controller.scheduleHide(instanceId);
          }
        }}
        onCloseAutoFocus={(event) => event.preventDefault()}
        onFocusOutside={(event) => event.preventDefault()}
        onOpenAutoFocus={(event) => event.preventDefault()}
        onPointerEnter={() => controller.enterCard(instanceId)}
        onPointerLeave={() => controller.scheduleHide(instanceId)}
      >
        <div className="min-w-0">
          <p className="font-medium text-foreground">
            {documentTitle ?? target.label}
          </p>
          {documentTitle && documentTitle !== target.label ? (
            <p className="mt-0.5 text-xs text-muted-foreground">
              {target.label}
            </p>
          ) : null}
          <div className="mt-2 max-h-80 overflow-y-auto pr-1 text-foreground/90">
            <MarkdownText
              className="text-sm [&_h1]:mb-3 [&_h1]:text-lg [&_h2]:mb-2 [&_h2]:mt-4 [&_h2]:text-base [&_h3]:mb-2 [&_h3]:mt-3 [&_h3]:text-sm [&_p]:my-2"
              presentation="citation-preview"
              suppressLinksAndImages
            >
              {previewText}
            </MarkdownText>
          </div>
        </div>
      </PopoverContent>
    </Popover>
  );
}
