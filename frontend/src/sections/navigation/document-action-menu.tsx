"use client";

import { useRef } from "react";
import type { MouseEvent, PointerEvent } from "react";
import { MoreHorizontal, Trash2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

interface DocumentMenuAction {
  label: string;
  onClick: () => void;
}

export function DocumentActionMenu({
  closeAction,
  disabled = false,
  documentTitle,
  removeAction,
}: {
  closeAction?: DocumentMenuAction;
  disabled?: boolean;
  documentTitle: string;
  removeAction?: DocumentMenuAction;
}) {
  const preventCloseAutoFocusRef = useRef(false);

  const stopCardClick = (event: MouseEvent) => {
    event.stopPropagation();
  };
  const selectAction = (action: DocumentMenuAction) => {
    preventCloseAutoFocusRef.current = true;
    action.onClick();
  };
  const handlePointerDown = (event: PointerEvent) => {
    event.stopPropagation();
  };

  return (
    <DropdownMenu modal={false}>
      <div
        className="pointer-events-auto shrink-0"
        onClick={stopCardClick}
        onMouseDown={stopCardClick}
      >
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            aria-label={`Document actions for ${documentTitle}`}
            disabled={disabled}
            onPointerDown={handlePointerDown}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align="start"
        collisionPadding={8}
        loop
        onClick={stopCardClick}
        onCloseAutoFocus={(event) => {
          if (!preventCloseAutoFocusRef.current) return;
          preventCloseAutoFocusRef.current = false;
          event.preventDefault();
        }}
        onMouseDown={stopCardClick}
      >
        {closeAction ? (
          <DropdownMenuItem
            textValue="Close"
            onSelect={() => selectAction(closeAction)}
          >
            <X className="size-4" />
            Close
          </DropdownMenuItem>
        ) : null}
        {removeAction ? (
          <DropdownMenuItem
            className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50"
            textValue="Remove"
            onSelect={() => selectAction(removeAction)}
          >
            <Trash2 className="size-4" />
            Remove
          </DropdownMenuItem>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
