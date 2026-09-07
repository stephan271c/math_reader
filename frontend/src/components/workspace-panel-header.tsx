import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

export function WorkspacePanelRow({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "box-content h-12 shrink-0 border-b border-border",
        className,
      )}
    >
      {children}
    </div>
  );
}

export function WorkspacePanelHeader({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <WorkspacePanelRow className={className}>
      <div className="flex h-full items-center justify-between gap-2 px-3">
        {children}
      </div>
    </WorkspacePanelRow>
  );
}
