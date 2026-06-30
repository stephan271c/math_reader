"use client";

import { Check, Loader2, X } from "lucide-react";
import type { FormEvent, KeyboardEvent, RefObject } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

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
