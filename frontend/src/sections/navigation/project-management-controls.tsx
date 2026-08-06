"use client";

import { Check, Loader2, X } from "lucide-react";
import {
  useEffect,
  useRef,
  type FocusEvent,
  type KeyboardEvent,
  type RefObject,
  type SubmitEvent,
} from "react";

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
import type { ProjectRead } from "@/lib/api/backend";
import { PROJECT_NAME_MAX_LENGTH } from "@/sections/navigation/project-rename-policy";

export type ProjectNavigationProject = Pick<ProjectRead, "id" | "name">;

interface CreateProjectInlineFormProps {
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  pending: boolean;
  required: boolean;
  onCancel: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
  onSubmit: (
    event: Pick<SubmitEvent<HTMLFormElement>, "preventDefault">,
  ) => void;
}

export function CreateProjectInlineForm({
  inputRef,
  name,
  pending,
  required,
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
        maxLength={PROJECT_NAME_MAX_LENGTH}
        placeholder="Project name"
        disabled={pending}
        onChange={(event) => onNameChange(event.target.value)}
        onKeyDown={onKeyDown}
        className="h-11 rounded-xl bg-card"
      />
      <Button
        type="submit"
        size="icon"
        className="h-11 w-11 shrink-0 bg-brand text-brand-foreground hover:bg-brand/90"
        disabled={!name.trim() || pending}
        title="Create project"
      >
        {pending ? (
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
          disabled={pending}
          onClick={onCancel}
          title="Cancel"
        >
          <X className="size-4" />
        </Button>
      )}
    </form>
  );
}

interface RenameProjectInlineFormProps {
  ariaLabel: string;
  inputClassName: string;
  name: string;
  pending: boolean;
  onCancel: () => void;
  onNameChange: (name: string) => void;
  onSubmit: () => void;
}

export function RenameProjectInlineForm({
  ariaLabel,
  inputClassName,
  name,
  pending,
  onCancel,
  onNameChange,
  onSubmit,
}: RenameProjectInlineFormProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const animationFrame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, []);

  const submitOrCancel = () => {
    if (pending) {
      return;
    }
    onSubmit();
  };

  const handleSubmit = (event: SubmitEvent<HTMLFormElement>) => {
    event.preventDefault();
    submitOrCancel();
  };

  const handleBlur = (event: FocusEvent<HTMLFormElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    submitOrCancel();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape") {
      return;
    }
    event.preventDefault();
    onCancel();
  };

  return (
    <form
      className="relative min-w-0 flex-1"
      onBlur={handleBlur}
      onSubmit={handleSubmit}
    >
      <Input
        ref={inputRef}
        value={name}
        maxLength={PROJECT_NAME_MAX_LENGTH}
        disabled={pending}
        aria-label={ariaLabel}
        className={inputClassName}
        onChange={(event) => onNameChange(event.target.value)}
        onKeyDown={handleKeyDown}
      />
      {pending && (
        <Loader2 className="pointer-events-none absolute right-2 top-1/2 size-4 -translate-y-1/2 animate-spin text-muted-foreground" />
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
