"use client";

import { createContext, use, useCallback, useRef } from "react";
import type {
  ComponentProps,
  KeyboardEvent,
  PointerEvent,
  ReactNode,
  Ref,
  SyntheticEvent,
} from "react";
import { MoreHorizontal, type LucideIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

type SelectAction = (action: () => void) => void;

const SidebarOverflowMenuContext = createContext<SelectAction | null>(null);

interface SidebarOverflowMenuProps {
  align?: "start" | "center" | "end";
  children: ReactNode;
  disabled?: boolean;
  onTriggerIntent?: () => void;
  triggerClassName?: string;
  triggerLabel: string;
  triggerRef?: Ref<HTMLButtonElement>;
}

type SidebarOverflowMenuItemProps = Omit<
  ComponentProps<typeof DropdownMenuItem>,
  "children" | "onSelect"
> & {
  children: string;
  icon: LucideIcon;
  onAction: () => void;
};

function useSelectAction() {
  const selectAction = use(SidebarOverflowMenuContext);
  if (!selectAction) {
    throw new Error(
      "SidebarOverflowMenu items must be rendered inside SidebarOverflowMenu.",
    );
  }
  return selectAction;
}

export function SidebarOverflowMenuItem({
  children,
  icon: Icon,
  onAction,
  textValue = children,
  ...props
}: SidebarOverflowMenuItemProps) {
  const selectAction = useSelectAction();
  return (
    <DropdownMenuItem
      {...props}
      textValue={textValue}
      onSelect={() => selectAction(onAction)}
    >
      <Icon aria-hidden="true" className="size-4" />
      {children}
    </DropdownMenuItem>
  );
}

export function SidebarOverflowMenuDestructiveItem({
  className,
  ...props
}: SidebarOverflowMenuItemProps) {
  return (
    <SidebarOverflowMenuItem
      className={cn(
        "text-red-600 focus:bg-red-50 data-[highlighted]:bg-red-50 dark:text-red-400 dark:focus:bg-red-950/50 dark:data-[highlighted]:bg-red-950/50",
        className,
      )}
      {...props}
    />
  );
}

export function SidebarOverflowMenu({
  align = "start",
  children,
  disabled = false,
  onTriggerIntent,
  triggerClassName,
  triggerLabel,
  triggerRef,
}: SidebarOverflowMenuProps) {
  const preventCloseAutoFocusRef = useRef(false);
  const afterCloseActionRef = useRef<(() => void) | null>(null);

  const stopPropagation = (event: SyntheticEvent) => {
    event.stopPropagation();
  };
  const selectAction = useCallback((action: () => void) => {
    preventCloseAutoFocusRef.current = true;
    afterCloseActionRef.current = action;
  }, []);
  const handleTriggerPointerDown = (event: PointerEvent) => {
    event.stopPropagation();
    onTriggerIntent?.();
  };
  const handleTriggerKeyDown = (event: KeyboardEvent) => {
    if (
      event.key === "ArrowDown" ||
      event.key === "Enter" ||
      event.key === " "
    ) {
      onTriggerIntent?.();
    }
  };

  return (
    <SidebarOverflowMenuContext value={selectAction}>
      <DropdownMenu modal={false}>
        <div
          className="pointer-events-auto shrink-0"
          onClick={stopPropagation}
          onMouseDown={stopPropagation}
          onPointerDown={stopPropagation}
        >
          <DropdownMenuTrigger asChild>
            <Button
              ref={triggerRef}
              type="button"
              variant="ghost"
              size="icon"
              className={cn(
                "size-8 hover:bg-accent hover:text-foreground",
                triggerClassName,
              )}
              aria-label={triggerLabel}
              disabled={disabled}
              onKeyDown={handleTriggerKeyDown}
              onPointerDown={handleTriggerPointerDown}
            >
              <MoreHorizontal className="size-4" />
            </Button>
          </DropdownMenuTrigger>
        </div>
        <DropdownMenuContent
          align={align}
          collisionPadding={8}
          loop
          onClick={stopPropagation}
          onCloseAutoFocus={(event) => {
            if (!preventCloseAutoFocusRef.current) return;
            preventCloseAutoFocusRef.current = false;
            event.preventDefault();
            // Run actions after the menu's focus scope unmounts so a dialog,
            // popover, or inline editor can safely claim focus.
            const action = afterCloseActionRef.current;
            afterCloseActionRef.current = null;
            action?.();
          }}
          onMouseDown={stopPropagation}
          onPointerDown={stopPropagation}
        >
          {children}
        </DropdownMenuContent>
      </DropdownMenu>
    </SidebarOverflowMenuContext>
  );
}

SidebarOverflowMenu.DestructiveItem = SidebarOverflowMenuDestructiveItem;
SidebarOverflowMenu.Item = SidebarOverflowMenuItem;
