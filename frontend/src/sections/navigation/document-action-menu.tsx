"use client";

import { Trash2, X } from "lucide-react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { SidebarOverflowMenu } from "./sidebar-overflow-menu";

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
  return (
    <SidebarOverflowMenu
      disabled={disabled}
      triggerClassName="text-muted-foreground"
      triggerLabel={`Document actions for ${documentTitle}`}
    >
      {(actionSelection) => (
        <>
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
