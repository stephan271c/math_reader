"use client";

import { useRef } from "react";
import type {
  KeyboardEvent,
  PointerEvent,
  ReactNode,
  SyntheticEvent,
} from "react";
import { MoreHorizontal } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

interface SidebarOverflowMenuProps {
  align?: "start" | "center" | "end";
  children: (actionSelection: (action: () => void) => () => void) => ReactNode;
  disabled?: boolean;
  onTriggerIntent?: () => void;
  triggerClassName?: string;
  triggerLabel: string;
}

export function SidebarOverflowMenu({
  align = "start",
  children,
  disabled = false,
  onTriggerIntent,
  triggerClassName,
  triggerLabel,
}: SidebarOverflowMenuProps) {
  const preventCloseAutoFocusRef = useRef(false);

  const stopPropagation = (event: SyntheticEvent) => {
    event.stopPropagation();
  };
  const actionSelection = (action: () => void) => () => {
    preventCloseAutoFocusRef.current = true;
    action();
  };
  const handleTriggerPointerDown = (event: PointerEvent) => {
    event.stopPropagation();
    onTriggerIntent?.();
  };
  const handleTriggerKeyDown = (event: KeyboardEvent) => {
    if (
      event.key === "ArrowDown" ||
      event.key === "Enter" ||
      event.key === " "
    ) {
      onTriggerIntent?.();
    }
  };

  return (
    <DropdownMenu modal={false}>
      <div
        className="pointer-events-auto shrink-0"
        onClick={stopPropagation}
        onMouseDown={stopPropagation}
        onPointerDown={stopPropagation}
      >
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={cn(
              "size-8 hover:bg-accent hover:text-foreground",
              triggerClassName,
            )}
            aria-label={triggerLabel}
            disabled={disabled}
            onKeyDown={handleTriggerKeyDown}
            onPointerDown={handleTriggerPointerDown}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align={align}
        collisionPadding={8}
        loop
        onClick={stopPropagation}
        onCloseAutoFocus={(event) => {
          if (!preventCloseAutoFocusRef.current) return;
          preventCloseAutoFocusRef.current = false;
          event.preventDefault();
        }}
        onMouseDown={stopPropagation}
        onPointerDown={stopPropagation}
      >
        {children(actionSelection)}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
