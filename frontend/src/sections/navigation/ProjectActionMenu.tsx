"use client";

import { useRef } from "react";
import type { KeyboardEvent, MouseEvent, PointerEvent } from "react";
import { MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

interface ProjectActionMenuProps {
  disabled?: boolean;
  projectName: string;
  onBeginProjectAction?: () => void;
  onDelete: () => void;
  onRename: () => void;
}

export function ProjectActionMenu({
  disabled,
  projectName,
  onBeginProjectAction,
  onDelete,
  onRename,
}: ProjectActionMenuProps) {
  const preventCloseAutoFocusRef = useRef(false);

  const stopRowClick = (event: MouseEvent) => {
    event.stopPropagation();
  };

  const handleActionSelect = (action: () => void) => {
    preventCloseAutoFocusRef.current = true;
    action();
  };

  const handleTriggerPointerDown = (event: PointerEvent) => {
    stopRowClick(event);
    onBeginProjectAction?.();
  };

  const handleTriggerKeyDown = (event: KeyboardEvent) => {
    if (
      event.key === "ArrowDown" ||
      event.key === "Enter" ||
      event.key === " "
    ) {
      onBeginProjectAction?.();
    }
  };

  return (
    <DropdownMenu modal={false}>
      <div onClick={stopRowClick} onMouseDown={stopRowClick}>
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 text-muted-foreground hover:bg-accent hover:text-foreground"
            aria-label={`Project actions for ${projectName}`}
            disabled={disabled}
            onKeyDown={handleTriggerKeyDown}
            onPointerDown={handleTriggerPointerDown}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align="end"
        collisionPadding={8}
        loop
        onClick={stopRowClick}
        onCloseAutoFocus={(event) => {
          if (!preventCloseAutoFocusRef.current) {
            return;
          }
          preventCloseAutoFocusRef.current = false;
          event.preventDefault();
        }}
        onMouseDown={stopRowClick}
      >
        <DropdownMenuItem
          textValue="Rename"
          onSelect={() => handleActionSelect(onRename)}
        >
          <Pencil className="size-4" />
          Rename
        </DropdownMenuItem>
        <DropdownMenuItem
          className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50 dark:text-red-400 dark:focus:bg-red-950/50 dark:data-[highlighted]:bg-red-950/50"
          textValue="Delete"
          onSelect={() => handleActionSelect(onDelete)}
        >
          <Trash2 className="size-4" />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
