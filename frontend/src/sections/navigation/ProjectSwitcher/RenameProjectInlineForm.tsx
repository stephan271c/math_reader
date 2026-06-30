"use client";

import { Loader2 } from "lucide-react";
import type { FormEvent, KeyboardEvent, RefObject } from "react";

import { Input } from "@/components/ui/input";

interface RenameProjectInlineFormProps {
  disabled: boolean;
  inputRef: RefObject<HTMLInputElement | null>;
  name: string;
  saving: boolean;
  onBlur: () => void;
  onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onNameChange: (name: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}

export function RenameProjectInlineForm({
  disabled,
  inputRef,
  name,
  saving,
  onBlur,
  onKeyDown,
  onNameChange,
  onSubmit,
}: RenameProjectInlineFormProps) {
  return (
    <form className="relative mt-2" onSubmit={onSubmit}>
      <Input
        id="projectName"
        ref={inputRef}
        value={name}
        maxLength={255}
        placeholder="Project name"
        disabled={disabled}
        onBlur={onBlur}
        onChange={(event) => onNameChange(event.target.value)}
        onKeyDown={onKeyDown}
        className="h-11 rounded-xl bg-white pr-10"
      />
      {saving && (
        <Loader2 className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
      )}
    </form>
  );
}
