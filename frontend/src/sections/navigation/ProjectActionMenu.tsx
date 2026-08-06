"use client";

import { Pencil, Trash2 } from "lucide-react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { SidebarOverflowMenu } from "@/sections/navigation/sidebar-overflow-menu";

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
  return (
    <SidebarOverflowMenu
      align="end"
      disabled={disabled}
      onTriggerIntent={onBeginProjectAction}
      triggerClassName="text-muted-foreground"
      triggerLabel={`Project actions for ${projectName}`}
    >
      {(actionSelection) => (
        <>
          <DropdownMenuItem
            textValue="Rename"
            onSelect={actionSelection(onRename)}
          >
            <Pencil className="size-4" />
            Rename
          </DropdownMenuItem>
          <DropdownMenuItem
            className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50 dark:text-red-400 dark:focus:bg-red-950/50 dark:data-[highlighted]:bg-red-950/50"
            textValue="Delete"
            onSelect={actionSelection(onDelete)}
          >
            <Trash2 className="size-4" />
            Delete
          </DropdownMenuItem>
        </>
      )}
    </SidebarOverflowMenu>
  );
}
