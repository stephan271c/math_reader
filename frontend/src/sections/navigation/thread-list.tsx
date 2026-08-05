"use client";

import { useRef } from "react";
import type { MouseEvent, PointerEvent } from "react";
import { MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { RenameProjectInlineForm } from "@/sections/navigation/project-management-controls";

export interface ThreadListItem {
  id: CanonicalThreadId;
  title: string;
}

interface ThreadListRename {
  name: string;
  pending: boolean;
  renamingThreadId: string | null;
  onCancel: () => void;
  onNameChange: (name: string) => void;
  onStart: (thread: ThreadListItem) => void;
  onSubmit: (thread: ThreadListItem) => void;
}

interface ThreadListProps {
  activeThreadId: string | null;
  deletingThreadId: string | null;
  loading: boolean;
  rename: ThreadListRename;
  threads: ThreadListItem[];
  onDeleteThread: (thread: ThreadListItem) => void;
  onSelectThread: (threadId: string) => void;
}

function ThreadActionMenu({
  deleting,
  disabled,
  thread,
  onDelete,
  onRename,
}: {
  deleting: boolean;
  disabled: boolean;
  thread: ThreadListItem;
  onDelete: () => void;
  onRename: () => void;
}) {
  const preventCloseAutoFocusRef = useRef(false);

  const stopRowClick = (event: MouseEvent) => {
    event.stopPropagation();
  };

  const handleActionSelect = (action: () => void) => {
    preventCloseAutoFocusRef.current = true;
    action();
  };

  const handleTriggerPointerDown = (event: PointerEvent) => {
    stopRowClick(event);
  };

  return (
    <DropdownMenu modal={false}>
      <div
        className="shrink-0"
        onClick={stopRowClick}
        onMouseDown={stopRowClick}
      >
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-8 opacity-100 transition-opacity hover:bg-slate-100 hover:text-slate-900 [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-focus-within:opacity-100 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:data-[state=open]:opacity-100"
            aria-label={`Thread actions for ${thread.title}`}
            disabled={disabled || deleting}
            onPointerDown={handleTriggerPointerDown}
          >
            <MoreHorizontal className="size-4" />
          </Button>
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        align="start"
        collisionPadding={8}
        loop
        onClick={stopRowClick}
        onCloseAutoFocus={(event) => {
          if (!preventCloseAutoFocusRef.current) {
            return;
          }
          preventCloseAutoFocusRef.current = false;
          event.preventDefault();
        }}
        onMouseDown={stopRowClick}
      >
        <DropdownMenuItem
          textValue="Rename"
          onSelect={() => handleActionSelect(onRename)}
        >
          <Pencil className="size-4" />
          Rename
        </DropdownMenuItem>
        <DropdownMenuItem
          className="text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50"
          disabled={deleting}
          textValue="Delete"
          onSelect={() => handleActionSelect(onDelete)}
        >
          <Trash2 className="size-4" />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function ThreadList(props: ThreadListProps) {
  return (
    <div className="flex flex-col gap-2">
      {props.loading &&
        Array.from({ length: 10 }).map((_, index) => (
          <Skeleton key={index} className="h-12 w-full rounded-2xl" />
        ))}

      {!props.loading && props.threads.length === 0 && (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-5 text-sm text-slate-600">
          No threads yet for this project.
        </div>
      )}

      {props.threads.map((thread) => (
        <div
          key={thread.id}
          className={cn(
            "group flex items-center gap-2 rounded-2xl border px-4 py-2 text-left transition-colors",
            thread.id === props.activeThreadId
              ? "border-[#2F6868] bg-[#2F6868]/8"
              : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50",
          )}
        >
          {props.rename.renamingThreadId === thread.id ? (
            <RenameProjectInlineForm
              ariaLabel={`Rename thread ${thread.title}`}
              inputClassName="h-9 rounded-lg bg-white pr-9 text-sm"
              name={props.rename.name}
              pending={props.rename.pending}
              onCancel={props.rename.onCancel}
              onNameChange={props.rename.onNameChange}
              onSubmit={() => props.rename.onSubmit(thread)}
            />
          ) : (
            <>
              <button
                type="button"
                aria-current={
                  thread.id === props.activeThreadId ? "page" : undefined
                }
                onClick={() => props.onSelectThread(thread.id)}
                className="min-w-0 flex-1 text-left"
              >
                <p className="truncate text-sm font-medium text-slate-900">
                  {thread.title}
                </p>
              </button>
              <ThreadActionMenu
                deleting={props.deletingThreadId === thread.id}
                disabled={props.rename.pending}
                thread={thread}
                onDelete={() => props.onDeleteThread(thread)}
                onRename={() => props.rename.onStart(thread)}
              />
            </>
          )}
        </div>
      ))}
    </div>
  );
}
