"use client";

import { Menu, MessageSquareText } from "lucide-react";

import { Button } from "@/components/ui/button";

interface MobileWorkspaceHeaderProps {
  activeDocumentLabel: string;
  activeProjectLabel: string;
  onOpenChat: () => void;
  onOpenNavigation: () => void;
}

export function MobileWorkspaceHeader(props: MobileWorkspaceHeaderProps) {
  return (
    <div className="border-b border-white/70 bg-white/60 px-3 py-3 backdrop-blur lg:hidden">
      <div className="flex items-center justify-between gap-3">
        <Button
          variant="outline"
          size="icon"
          title="Open navigation panel"
          aria-label="Open navigation panel"
          onClick={props.onOpenNavigation}
        >
          <Menu className="size-4" />
        </Button>

        <div className="min-w-0 flex-1 text-center">
          <p className="truncate text-xs font-semibold uppercase tracking-[0.22em] text-slate-500">
            {props.activeProjectLabel}
          </p>
          <p className="truncate text-sm font-semibold text-slate-900">
            {props.activeDocumentLabel}
          </p>
        </div>

        <Button
          variant="outline"
          size="icon"
          title="Open chat panel"
          aria-label="Open chat panel"
          onClick={props.onOpenChat}
        >
          <MessageSquareText className="size-4" />
        </Button>
      </div>
    </div>
  );
}
