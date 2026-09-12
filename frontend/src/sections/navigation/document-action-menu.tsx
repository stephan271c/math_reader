"use client";

import type { Ref } from "react";
import { Info, Trash2, X } from "lucide-react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { SidebarOverflowMenu } from "./sidebar-overflow-menu";

interface DocumentMenuAction {
  label: string;
  onClick: () => void;
}

export function DocumentActionMenu({
  closeAction,
  detailsAction,
  disabled = false,
  documentTitle,
  removeAction,
  triggerRef,
}: {
  closeAction?: DocumentMenuAction;
  detailsAction?: DocumentMenuAction;
  disabled?: boolean;
  documentTitle: string;
  removeAction?: DocumentMenuAction;
  triggerRef?: Ref<HTMLButtonElement>;
}) {
  return (
    <SidebarOverflowMenu
      disabled={disabled}
      triggerRef={triggerRef}
      triggerClassName="text-muted-foreground [@media(pointer:coarse)]:size-11"
      triggerLabel={`Document actions for ${documentTitle}`}
    >
      {(actionSelection) => (
        <>
          {detailsAction ? (
            <DropdownMenuItem
              textValue={detailsAction.label}
              onSelect={actionSelection(detailsAction.onClick, "after-close")}
            >
              <Info className="size-4" />
              {detailsAction.label}
            </DropdownMenuItem>
          ) : null}
          {closeAction ? (
            <DropdownMenuItem
              textValue="Close"
              onSelect={actionSelection(closeAction.onClick)}
            >
              <X className="size-4" />
              Close
            </DropdownMenuItem>
          ) : null}
          {removeAction ? (
            <DropdownMenuItem
              className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50 dark:text-red-400 dark:focus:bg-red-950/50 dark:data-[highlighted]:bg-red-950/50"
              textValue="Remove"
              onSelect={actionSelection(removeAction.onClick)}
            >
              <Trash2 className="size-4" />
              Remove
            </DropdownMenuItem>
          ) : null}
        </>
      )}
    </SidebarOverflowMenu>
  );
}
