"use client";

import Image from "next/image";
import { SquarePen } from "lucide-react";

import { Button } from "@/components/ui/button";
import { WorkspacePanelHeader } from "@/components/workspace-panel-header";

interface ChatHeaderProps {
  newChatDisabled: boolean;
  onNewThread: () => void;
}

export function ChatHeader(props: ChatHeaderProps) {
  return (
    <WorkspacePanelHeader className="bg-card/40 backdrop-blur">
      <div className="flex min-w-0 items-center gap-2">
        <div className="flex size-9 items-center justify-center rounded-lg border border-border bg-card/80">
          <Image
            src="/new_favicon.png"
            alt=""
            width={24}
            height={24}
            aria-hidden="true"
            className="rounded-lg"
            priority
          />
        </div>
        <div className="min-w-0">
          <h2 className="truncate text-base font-semibold text-foreground">
            Agent Chat
          </h2>
        </div>
      </div>

      <Button
        variant="ghost"
        size="icon"
        title={
          props.newChatDisabled
            ? "Select a project to start a chat"
            : "New chat"
        }
        aria-label="New chat"
        disabled={props.newChatDisabled}
        onClick={props.onNewThread}
      >
        <SquarePen className="size-4" />
      </Button>
    </WorkspacePanelHeader>
  );
}
