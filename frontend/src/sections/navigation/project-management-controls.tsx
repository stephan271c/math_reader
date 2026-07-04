"use client";

import { Check, Loader2, X } from "lucide-react";
import type { FormEvent, KeyboardEvent, RefObject } from "react";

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
import { Input } from "@/components/ui/input";
import type { ProjectRead } from "@/lib/backend-api";

export type ProjectNavigationProject = Pick<ProjectRead, "id" | "name">;

interface CreateProjectInlineFormProps {
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  required: boolean;
  saving: boolean;
  onCancel: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}

export function CreateProjectInlineForm({
  disabled,
  inputRef,
  name,
  required,
  saving,
  onCancel,
  onKeyDown,
  onNameChange,
  onSubmit,
}: CreateProjectInlineFormProps) {
  return (
    <form className="mt-2 flex items-center gap-2" onSubmit={onSubmit}>
      <Input
        id="projectName"
        ref={inputRef}
        value={name}
        maxLength={255}
        placeholder="Project name"
        disabled={disabled}
        onChange={(event) => onNameChange(event.target.value)}
        onKeyDown={onKeyDown}
        className="h-11 rounded-xl bg-white"
      />
      <Button
        type="submit"
        size="icon"
        className="h-11 w-11 shrink-0 bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
        disabled={!name.trim() || disabled}
        title="Create project"
      >
        {saving ? (
          <Loader2 className="size-4 animate-spin" />
        ) : (
          <Check className="size-4" />
        )}
      </Button>
      {!required && (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="h-11 w-11 shrink-0"
          disabled={disabled}
          onClick={onCancel}
          title="Cancel"
        >
          <X className="size-4" />
        </Button>
      )}
    </form>
  );
}

interface DeleteProjectDialogProps {
  deleting: boolean;
  project: ProjectNavigationProject | null;
  onConfirm: () => void;
  onOpenChange: (open: boolean) => void;
}

export function DeleteProjectDialog({
  deleting,
  project,
  onConfirm,
  onOpenChange,
}: DeleteProjectDialogProps) {
  return (
    <Dialog open={!!project} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Delete project?</DialogTitle>
          <DialogDescription>
            This will permanently delete &ldquo;{project?.name ?? ""}&rdquo; and
            all chat threads in the project. Documents are deleted only when
            they are not linked to another project.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <DialogClose asChild>
            <Button variant="outline" disabled={deleting}>
              Cancel
            </Button>
          </DialogClose>
          <Button
            variant="destructive"
            disabled={deleting || !project}
            onClick={onConfirm}
          >
            {deleting && <Loader2 className="size-4 animate-spin" />}
            Delete
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
