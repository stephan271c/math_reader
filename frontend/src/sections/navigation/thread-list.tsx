"use client";

import { Pencil, Trash2 } from "lucide-react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { HoverScrollText } from "@/components/ui/hover-scroll-text";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { RenameProjectInlineForm } from "@/sections/navigation/project-management-controls";
import { SidebarOverflowMenu } from "@/sections/navigation/sidebar-overflow-menu";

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
  return (
    <SidebarOverflowMenu
      disabled={disabled || deleting}
      triggerClassName="opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-focus-within:opacity-100 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:data-[state=open]:opacity-100"
      triggerLabel={`Thread actions for ${thread.title}`}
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
            disabled={deleting}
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

export function ThreadList(props: ThreadListProps) {
  return (
    <div className="flex flex-col">
      {props.loading &&
        Array.from({ length: 10 }).map((_, index) => (
          <Skeleton key={index} className="h-8 w-full rounded-lg" />
        ))}

      {!props.loading && props.threads.length === 0 && (
        <div className="rounded-2xl border border-dashed border-border bg-muted px-4 py-5 text-sm text-muted-foreground">
          No threads yet for this project.
        </div>
      )}

      {props.threads.map((thread) => (
        <div
          key={thread.id}
          data-thread-row
          data-hover-scroll
          className={cn(
            "group flex min-h-8 items-center gap-2 rounded-lg pl-3 pr-0.5 text-left transition-colors",
            thread.id === props.activeThreadId
              ? "bg-brand/12 dark:bg-brand/8"
              : "bg-transparent hover:bg-brand/10 dark:hover:bg-accent",
          )}
        >
          {props.rename.renamingThreadId === thread.id ? (
            <RenameProjectInlineForm
              ariaLabel={`Rename thread ${thread.title}`}
              inputClassName="h-9 rounded-lg bg-card pr-9 text-sm"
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
                <HoverScrollText className="text-sm font-medium text-foreground">
                  {thread.title}
                </HoverScrollText>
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
