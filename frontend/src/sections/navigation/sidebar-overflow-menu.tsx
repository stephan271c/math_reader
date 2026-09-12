"use client";

import { useRef } from "react";
import type {
  KeyboardEvent,
  PointerEvent,
  ReactNode,
  Ref,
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
  children: (
    actionSelection: (action: () => void, timing?: "after-close") => () => void,
  ) => ReactNode;
  disabled?: boolean;
  onTriggerIntent?: () => void;
  triggerClassName?: string;
  triggerLabel: string;
  triggerRef?: Ref<HTMLButtonElement>;
}

export function SidebarOverflowMenu({
  align = "start",
  children,
  disabled = false,
  onTriggerIntent,
  triggerClassName,
  triggerLabel,
  triggerRef,
}: SidebarOverflowMenuProps) {
  const preventCloseAutoFocusRef = useRef(false);
  const afterCloseActionRef = useRef<(() => void) | null>(null);

  const stopPropagation = (event: SyntheticEvent) => {
    event.stopPropagation();
  };
  const actionSelection =
    (action: () => void, timing?: "after-close") => () => {
      preventCloseAutoFocusRef.current = true;
      if (timing === "after-close") {
        afterCloseActionRef.current = action;
      } else {
        action();
      }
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
            ref={triggerRef}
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
          // A second overlay must wait for this menu's animated focus scope to unmount.
          const action = afterCloseActionRef.current;
          afterCloseActionRef.current = null;
          action?.();
        }}
        onMouseDown={stopPropagation}
        onPointerDown={stopPropagation}
      >
        {children(actionSelection)}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
