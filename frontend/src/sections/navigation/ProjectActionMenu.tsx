"use client";

import { useId, useState, type FocusEvent, type MouseEvent } from "react";
import { MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";

interface ProjectActionMenuProps {
  disabled?: boolean;
  projectName: string;
  onDelete: () => void;
  onRename: () => void;
}

export function ProjectActionMenu({
  disabled,
  projectName,
  onDelete,
  onRename,
}: ProjectActionMenuProps) {
  const [open, setOpen] = useState(false);
  const menuId = useId();

  const stopRowClick = (event: MouseEvent) => {
    event.stopPropagation();
  };

  const handleBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    setOpen(false);
  };

  return (
    <div
      className="relative"
      onBlur={handleBlur}
      onClick={stopRowClick}
      onMouseDown={stopRowClick}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          setOpen(false);
        }
      }}
    >
      <Button
        type="button"
        variant="ghost"
        size="icon"
        className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
        aria-controls={open ? menuId : undefined}
        aria-expanded={open}
        aria-haspopup="menu"
        aria-label={`Project actions for ${projectName}`}
        disabled={disabled}
        onClick={() => setOpen((current) => !current)}
      >
        <MoreHorizontal className="size-4" />
      </Button>

      {open && (
        <div
          id={menuId}
          role="menu"
          className="absolute right-0 top-9 z-30 w-36 rounded-lg border border-slate-200 bg-white p-1 shadow-lg"
        >
          <button
            type="button"
            role="menuitem"
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-slate-700 hover:bg-slate-100 focus-visible:bg-slate-100 focus-visible:outline-none"
            onClick={() => {
              setOpen(false);
              onRename();
            }}
          >
            <Pencil className="size-4" />
            Rename
          </button>
          <button
            type="button"
            role="menuitem"
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-red-600 hover:bg-red-50 focus-visible:bg-red-50 focus-visible:outline-none"
            onClick={() => {
              setOpen(false);
              onDelete();
            }}
          >
            <Trash2 className="size-4" />
            Delete
          </button>
        </div>
      )}
    </div>
  );
}
