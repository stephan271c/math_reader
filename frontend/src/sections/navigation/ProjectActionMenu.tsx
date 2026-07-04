"use client";

import {
  useEffect,
  useId,
  useRef,
  useState,
  type FocusEvent,
  type KeyboardEvent,
  type MouseEvent,
} from "react";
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
  const triggerRef = useRef<HTMLButtonElement>(null);
  const renameItemRef = useRef<HTMLButtonElement>(null);
  const deleteItemRef = useRef<HTMLButtonElement>(null);
  const initialFocusIndexRef = useRef(0);

  const menuItemRefs = [renameItemRef, deleteItemRef];

  const stopRowClick = (event: MouseEvent) => {
    event.stopPropagation();
  };

  const focusMenuItem = (index: number) => {
    menuItemRefs[index]?.current?.focus();
  };

  const openMenu = (focusIndex = 0) => {
    initialFocusIndexRef.current = focusIndex;
    setOpen(true);
  };

  const closeMenu = ({ restoreFocus = false } = {}) => {
    setOpen(false);
    if (restoreFocus) {
      window.requestAnimationFrame(() => {
        triggerRef.current?.focus();
      });
    }
  };

  useEffect(() => {
    if (!open) {
      return;
    }

    const animationFrame = window.requestAnimationFrame(() => {
      const itemRef =
        initialFocusIndexRef.current === 0 ? renameItemRef : deleteItemRef;
      itemRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(animationFrame);
  }, [open]);

  useEffect(() => {
    if (disabled) {
      setOpen(false);
    }
  }, [disabled]);

  const handleBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    closeMenu();
  };

  const handleTriggerKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      openMenu(0);
      return;
    }
    if (event.key === "ArrowUp") {
      event.preventDefault();
      openMenu(menuItemRefs.length - 1);
    }
  };

  const handleMenuKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeMenu({ restoreFocus: true });
      return;
    }

    if (
      event.key !== "ArrowDown" &&
      event.key !== "ArrowUp" &&
      event.key !== "Home" &&
      event.key !== "End"
    ) {
      return;
    }

    event.preventDefault();
    const currentIndex = menuItemRefs.findIndex(
      (itemRef) => itemRef.current === document.activeElement,
    );
    const focusedIndex = currentIndex >= 0 ? currentIndex : 0;
    if (event.key === "Home") {
      focusMenuItem(0);
      return;
    }
    if (event.key === "End") {
      focusMenuItem(menuItemRefs.length - 1);
      return;
    }
    const offset = event.key === "ArrowDown" ? 1 : -1;
    const nextIndex =
      (focusedIndex + offset + menuItemRefs.length) % menuItemRefs.length;
    focusMenuItem(nextIndex);
  };

  return (
    <div
      className="relative"
      onBlur={handleBlur}
      onClick={stopRowClick}
      onMouseDown={stopRowClick}
    >
      <Button
        ref={triggerRef}
        type="button"
        variant="ghost"
        size="icon"
        className="size-8 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
        aria-controls={open ? menuId : undefined}
        aria-expanded={open}
        aria-haspopup="menu"
        aria-label={`Project actions for ${projectName}`}
        disabled={disabled}
        onClick={() => {
          if (open) {
            closeMenu();
          } else {
            openMenu(0);
          }
        }}
        onKeyDown={handleTriggerKeyDown}
      >
        <MoreHorizontal className="size-4" />
      </Button>

      {open && (
        <div
          id={menuId}
          role="menu"
          aria-orientation="vertical"
          className="absolute right-0 top-9 z-30 w-36 rounded-lg border border-slate-200 bg-white p-1 shadow-lg"
          onKeyDown={handleMenuKeyDown}
        >
          <button
            ref={renameItemRef}
            type="button"
            role="menuitem"
            tabIndex={-1}
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-slate-700 hover:bg-slate-100 focus-visible:bg-slate-100 focus-visible:outline-none"
            onClick={() => {
              closeMenu();
              onRename();
            }}
          >
            <Pencil className="size-4" />
            Rename
          </button>
          <button
            ref={deleteItemRef}
            type="button"
            role="menuitem"
            tabIndex={-1}
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-red-600 hover:bg-red-50 focus-visible:bg-red-50 focus-visible:outline-none"
            onClick={() => {
              closeMenu();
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
