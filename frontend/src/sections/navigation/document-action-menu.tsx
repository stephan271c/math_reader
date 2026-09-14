"use client";

import type { Ref } from "react";
import { Info, Trash2 } from "lucide-react";

import { SidebarOverflowMenu } from "./sidebar-overflow-menu";

interface DocumentMenuAction {
  label: string;
  onClick: () => void;
}

export function DocumentActionMenu({
  detailsAction,
  disabled = false,
  documentTitle,
  removeAction,
  triggerRef,
}: {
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
      {detailsAction ? (
        <SidebarOverflowMenu.Item icon={Info} onAction={detailsAction.onClick}>
          {detailsAction.label}
        </SidebarOverflowMenu.Item>
      ) : null}
      {removeAction ? (
        <SidebarOverflowMenu.DestructiveItem
          icon={Trash2}
          onAction={removeAction.onClick}
        >
          Remove
        </SidebarOverflowMenu.DestructiveItem>
      ) : null}
    </SidebarOverflowMenu>
  );
}
