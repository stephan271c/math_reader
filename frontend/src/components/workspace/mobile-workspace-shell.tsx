"use client";

import type { ReactNode } from "react";
import { Menu, MessageSquareText } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";

interface MobileWorkspaceHeaderProps {
  activeDocumentLabel: string;
  activeProjectLabel: string;
  onOpenChat: () => void;
  onOpenNavigation: () => void;
}

interface MobileWorkspaceSheetsProps {
  chat: ReactNode;
  chatOpen: boolean;
  navigation: ReactNode;
  navigationOpen: boolean;
  onChatOpenChange: (open: boolean) => void;
  onNavigationOpenChange: (open: boolean) => void;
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

export function MobileWorkspaceSheets(props: MobileWorkspaceSheetsProps) {
  return (
    <>
      <Sheet
        open={props.navigationOpen}
        onOpenChange={props.onNavigationOpenChange}
      >
        <SheetContent
          side="left"
          className="flex w-[92vw] max-w-none flex-col p-0 sm:max-w-md"
        >
          <SheetHeader className="border-b border-slate-200">
            <SheetTitle>Navigation</SheetTitle>
          </SheetHeader>
          <div className="min-h-0 flex-1">{props.navigation}</div>
        </SheetContent>
      </Sheet>

      <Sheet open={props.chatOpen} onOpenChange={props.onChatOpenChange}>
        <SheetContent
          side="right"
          className="flex w-[96vw] max-w-none flex-col p-0 sm:max-w-xl"
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Chat</SheetTitle>
          </SheetHeader>
          <div className="min-h-0 flex-1">{props.chat}</div>
        </SheetContent>
      </Sheet>
    </>
  );
}
