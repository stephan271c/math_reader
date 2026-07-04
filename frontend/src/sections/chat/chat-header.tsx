"use client";

import Image from "next/image";
import { SquarePen } from "lucide-react";

import { Button } from "@/components/ui/button";

interface ChatHeaderProps {
  onNewThread: () => void;
}

export function ChatHeader(props: ChatHeaderProps) {
  return (
    <div className="border-b border-slate-200 bg-white/40 px-4 py-3 backdrop-blur">
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <div className="rounded-xl border border-slate-200 bg-white/80 p-1">
            <Image
              src="/new_favicon.png"
              alt=""
              width={32}
              height={32}
              aria-hidden="true"
              className="rounded-lg"
              priority
            />
          </div>
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold uppercase tracking-[0.24em] text-slate-500">
              Research Chat
            </h2>
            <p className="truncate text-base font-semibold text-slate-900">
              Agent Chat
            </p>
          </div>
        </div>

        <Button
          variant="ghost"
          size="icon"
          title="New chat"
          aria-label="New chat"
          onClick={props.onNewThread}
        >
          <SquarePen className="size-4" />
        </Button>
      </div>
    </div>
  );
}
