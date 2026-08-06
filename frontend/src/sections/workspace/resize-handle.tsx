"use client";

import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import { GripVertical } from "lucide-react";

import { cn } from "@/lib/utils";

export function ResizeHandle(props: {
  active: boolean;
  label: string;
  onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => void;
  onKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => void;
}) {
  return (
    <button
      type="button"
      role="separator"
      aria-label={props.label}
      aria-orientation="vertical"
      title={props.label}
      onPointerDown={props.onPointerDown}
      onKeyDown={props.onKeyDown}
      className={cn(
        "absolute top-0 z-30 flex h-full w-3 cursor-col-resize items-center justify-center text-muted-foreground outline-none transition-colors hover:bg-brand/8 hover:text-brand focus-visible:bg-brand/10 focus-visible:text-brand",
        "-left-1.5",
        props.active && "bg-brand/10 text-brand",
      )}
    >
      <GripVertical className="size-4" />
    </button>
  );
}
