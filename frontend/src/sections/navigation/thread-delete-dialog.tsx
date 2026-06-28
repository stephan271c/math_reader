"use client";

import { Loader2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

import type { ThreadListItem } from "./thread-list";

interface ThreadDeleteDialogProps {
  deletingThreadId: string | null;
  thread: ThreadListItem | null;
  onConfirmDelete: () => void;
  onOpenChange: (open: boolean) => void;
}

export function ThreadDeleteDialog(props: ThreadDeleteDialogProps) {
  return (
    <Dialog open={props.thread !== null} onOpenChange={props.onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Delete thread?</DialogTitle>
          <DialogDescription>
            This will permanently delete &ldquo;{props.thread?.preview}&rdquo;
            and its messages.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <DialogClose asChild>
            <Button
              variant="outline"
              disabled={props.deletingThreadId !== null}
            >
              Cancel
            </Button>
          </DialogClose>
          <Button
            variant="destructive"
            disabled={props.deletingThreadId !== null}
            onClick={props.onConfirmDelete}
          >
            {props.deletingThreadId !== null && (
              <Loader2 className="size-4 animate-spin" />
            )}
            Delete
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
