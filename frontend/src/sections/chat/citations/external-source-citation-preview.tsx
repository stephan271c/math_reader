"use client";

import {
  useCallback,
  useEffect,
  useId,
  useRef,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from "react";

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
import { ExternalSourcePreviewBody } from "@/sections/chat/citations/external-source-preview";
import type { ExternalSourceCitationTarget } from "@/sections/chat/citations/targets";

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
].join(",");

function focusElement(element: HTMLElement | null): boolean {
  if (element === null) return false;
  element.focus();
  return document.activeElement === element;
}

function focusNextControlAfterMarker(
  marker: HTMLElement | null,
  instanceId: string,
): boolean {
  if (marker === null) return false;
  const focusable = [
    ...document.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
  ];
  const markerIndex = focusable.indexOf(marker);
  if (markerIndex < 0) return false;
  for (const candidate of focusable.slice(markerIndex + 1)) {
    if (
      candidate.hasAttribute("data-radix-focus-guard") ||
      candidate.closest(`[data-citation-preview-region="${instanceId}"]`) !==
        null
    ) {
      continue;
    }
    if (focusElement(candidate)) return true;
  }
  return false;
}

function bypassRadixForwardTabLoop(event: KeyboardEvent<HTMLElement>): void {
  if (event.key === "Tab" && !event.shiftKey) event.stopPropagation();
}

export function ExternalSourceCitationMarker({
  children,
  className,
  target,
}: {
  children: ReactNode;
  className?: string;
  target: ExternalSourceCitationTarget;
}) {
  const controller = useCitationPreviewPopover();
  const cancelInstance = controller?.cancelInstance;
  const reactId = useId();
  const markerRef = useRef<HTMLAnchorElement>(null);
  const sourceLinkRef = useRef<HTMLAnchorElement>(null);
  const instanceId = `external-source-${reactId.replaceAll(":", "")}`;
  const contentId = `${instanceId}-preview`;
  const open = controller?.activeInstanceId === instanceId;
  const closeAndRestoreFocus = useCallback(() => {
    focusElement(markerRef.current);
    controller?.close(instanceId);
  }, [controller, instanceId]);
  const focusNextControl = useCallback(
    () => focusNextControlAfterMarker(markerRef.current, instanceId),
    [instanceId],
  );

  useEffect(
    () => () => cancelInstance?.(instanceId),
    [cancelInstance, instanceId],
  );

  const anchor = (
    <a
      aria-describedby={open ? contentId : undefined}
      className={cn(
        "mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded border border-amber-300 bg-amber-50 px-1 text-[11px] font-semibold leading-none text-amber-900 transition-colors hover:bg-amber-100 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200 dark:hover:bg-amber-900/60",
        className,
      )}
      data-citation-preview-region={instanceId}
      href={target.entry.canonical_url}
      ref={markerRef}
      onBlur={(event) => {
        if (!remainsInsideCitationPreviewRegion(event, instanceId)) {
          controller?.scheduleHide(instanceId);
        }
      }}
      onFocus={() => controller?.focus(instanceId)}
      onKeyDown={(event: KeyboardEvent<HTMLAnchorElement>) => {
        if (
          event.key === "Tab" &&
          !event.shiftKey &&
          open &&
          focusElement(sourceLinkRef.current)
        ) {
          event.preventDefault();
        }
      }}
      onPointerEnter={() => controller?.scheduleShow(instanceId)}
      onPointerLeave={() => controller?.scheduleHide(instanceId)}
      rel="noopener noreferrer"
      target="_blank"
    >
      {children}
    </a>
  );

  if (!controller) return anchor;
  return (
    <Popover
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) controller.close(instanceId);
      }}
    >
      <PopoverAnchor asChild>{anchor}</PopoverAnchor>
      <PopoverContent
        id={contentId}
        role="dialog"
        aria-label={`${target.entry.title} source preview`}
        align="start"
        className="w-[min(36rem,calc(100vw-2rem))] p-3"
        data-citation-preview-region={instanceId}
        onBlurCapture={(event) => {
          if (!remainsInsideCitationPreviewRegion(event, instanceId)) {
            controller.scheduleHide(instanceId);
          }
        }}
        onCloseAutoFocus={(event) => event.preventDefault()}
        onEscapeKeyDown={(event) => {
          closeAndRestoreFocus();
          event.preventDefault();
        }}
        onFocusCapture={() => controller.enterCard(instanceId)}
        onFocusOutside={(event) => event.preventDefault()}
        onOpenAutoFocus={(event) => event.preventDefault()}
        onPointerEnter={(_event: PointerEvent<HTMLDivElement>) =>
          controller.enterCard(instanceId)
        }
        onPointerLeave={() => controller.scheduleHide(instanceId)}
      >
        <div onKeyDown={bypassRadixForwardTabLoop}>
          <div className="mb-2 min-w-0">
            <a
              className="font-medium underline decoration-border underline-offset-2 hover:decoration-foreground"
              href={target.entry.canonical_url}
              ref={sourceLinkRef}
              onKeyDown={(event) => {
                if (
                  event.key === "Tab" &&
                  event.shiftKey &&
                  focusElement(markerRef.current)
                ) {
                  event.preventDefault();
                }
              }}
              rel="noopener noreferrer"
              target="_blank"
            >
              {target.entry.title}
            </a>
            <p className="mt-0.5 text-xs text-muted-foreground">
              {target.entry.source === "wikipedia"
                ? "Wikipedia contributors · CC BY-SA"
                : target.entry.source === "nlab"
                  ? "nLab"
                  : "Stacks Project"}
              {target.entry.section ? ` · ${target.entry.section}` : ""}
            </p>
          </div>
          <div className="text-xs">
            <ExternalSourcePreviewBody
              onForwardTabExit={focusNextControl}
              target={target}
            />
          </div>
        </div>
      </PopoverContent>
    </Popover>
  );
}
