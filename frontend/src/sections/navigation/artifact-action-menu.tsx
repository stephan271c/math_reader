"use client";

import { Pencil, Trash2 } from "lucide-react";

import { SidebarOverflowMenu } from "@/sections/navigation/sidebar-overflow-menu";

export function ArtifactActionMenu({
  artifactTitle,
  disabled,
  onRemove,
  onRename,
}: {
  artifactTitle: string;
  disabled: boolean;
  onRemove: () => void;
  onRename: () => void;
}) {
  return (
    <SidebarOverflowMenu
      disabled={disabled}
      triggerClassName="text-muted-foreground [@media(pointer:coarse)]:size-11"
      triggerLabel={`Artifact actions for ${artifactTitle}`}
    >
      <SidebarOverflowMenu.Item icon={Pencil} onAction={onRename}>
        Rename
      </SidebarOverflowMenu.Item>
      <SidebarOverflowMenu.DestructiveItem icon={Trash2} onAction={onRemove}>
        Remove
      </SidebarOverflowMenu.DestructiveItem>
    </SidebarOverflowMenu>
  );
}
