"use client";

import { Check, Loader2, X } from "lucide-react";
import {
  useEffect,
  useRef,
  type FocusEvent,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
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
import type { ProjectRead } from "@/lib/backend-api";

export type ProjectNavigationProject = Pick<ProjectRead, "id" | "name">;

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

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

interface RenameProjectInlineFormProps {
  ariaLabel: string;
  currentName: string;
  disabled: boolean;
  inputClassName: string;
  name: string;
  saving: boolean;
  onCancel: () => void;
  onNameChange: (name: string) => void;
  onSubmit: () => void;
}

export function RenameProjectInlineForm({
  ariaLabel,
  currentName,
  disabled,
  inputClassName,
  name,
  saving,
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
    if (disabled) {
      return;
    }
    const projectName = normalizeProjectNameDraft(name);
    if (
      !projectName ||
      projectName === normalizeProjectNameDraft(currentName)
    ) {
      onCancel();
      return;
    }
    onSubmit();
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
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
        maxLength={255}
        disabled={disabled}
        aria-label={ariaLabel}
        className={inputClassName}
        onChange={(event) => onNameChange(event.target.value)}
        onKeyDown={handleKeyDown}
      />
      {saving && (
        <Loader2 className="pointer-events-none absolute right-2 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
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
