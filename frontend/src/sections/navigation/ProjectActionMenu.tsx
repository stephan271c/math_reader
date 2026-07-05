"use client";

import { useRef } from "react";
import type { MouseEvent } from "react";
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
  onDelete: () => void;
  onRename: () => void;
}

export function ProjectActionMenu({
  disabled,
  projectName,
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

  return (
    <DropdownMenu modal={false}>
      <div
        data-project-action-menu
        onClick={stopRowClick}
        onMouseDown={stopRowClick}
      >
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            aria-label={`Project actions for ${projectName}`}
            disabled={disabled}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align="end"
        collisionPadding={8}
        loop
        data-project-action-menu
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
          className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50"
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
