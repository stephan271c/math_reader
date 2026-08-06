"use client";

import { useRef } from "react";
import type { ReactNode, SyntheticEvent } from "react";
import { MoreHorizontal } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

interface SidebarOverflowMenuProps {
  children: (actionSelection: (action: () => void) => () => void) => ReactNode;
  disabled?: boolean;
  triggerClassName?: string;
  triggerLabel: string;
}

export function SidebarOverflowMenu({
  children,
  disabled = false,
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
              "size-8 hover:bg-slate-100 hover:text-slate-900",
              triggerClassName,
            )}
            aria-label={triggerLabel}
            disabled={disabled}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align="start"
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
