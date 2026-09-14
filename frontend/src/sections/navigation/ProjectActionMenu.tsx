"use client";

import { Pencil, Trash2 } from "lucide-react";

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
      <SidebarOverflowMenu.Item icon={Pencil} onAction={onRename}>
        Rename
      </SidebarOverflowMenu.Item>
      <SidebarOverflowMenu.DestructiveItem icon={Trash2} onAction={onDelete}>
        Delete
      </SidebarOverflowMenu.DestructiveItem>
    </SidebarOverflowMenu>
  );
}
