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
        "absolute top-0 z-30 hidden h-full w-3 cursor-col-resize items-center justify-center text-slate-400 outline-none transition-colors hover:bg-[#2F6868]/8 hover:text-[#2F6868] focus-visible:bg-[#2F6868]/10 focus-visible:text-[#2F6868] lg:flex",
        "-left-1.5",
        props.active && "bg-[#2F6868]/10 text-[#2F6868]",
      )}
    >
      <GripVertical className="size-4" />
    </button>
  );
}
