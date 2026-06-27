"use client";

import {
  type ReactNode,
  type RefObject,
  useCallback,
  useEffect,
  useRef,
} from "react";
import { X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useOverlayPortalContainer } from "@/components/ui/overlay-portal";
import { cn } from "@/lib/utils";

type WorkspaceMobileDrawerSide = "left" | "right";
type WorkspaceMobileDrawerChrome = "header" | "floating" | "title-only";

interface WorkspaceMobileDrawerProps {
  children: ReactNode;
  className?: string;
  closeLabel: string;
  isDesktop: boolean;
  mobileChrome: WorkspaceMobileDrawerChrome;
  onClose: () => void;
  open: boolean;
  side: WorkspaceMobileDrawerSide;
  title: ReactNode;
  titleId: string;
}

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled]):not([role='separator'])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  "[tabindex]:not([tabindex='-1'])",
].join(",");

function getFocusableElements(container: HTMLElement) {
  return Array.from(
    container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
  ).filter((element) => {
    if (element.getAttribute("aria-hidden") === "true") return false;
    if (element.closest("[aria-hidden='true'],[inert]")) return false;
    return true;
  });
}

function containsNode(container: HTMLElement | null, node: EventTarget | null) {
  return node instanceof Node && container?.contains(node) === true;
}

function getInertProps(isInert: boolean) {
  return isInert ? { "aria-hidden": true, inert: true } : {};
}

function useLatestRef<T>(value: T) {
  const ref = useRef(value);
  ref.current = value;
  return ref;
}

function useWorkspaceMobileDrawerFocus({
  active,
  drawerRef,
  onClose,
}: {
  active: boolean;
  drawerRef: RefObject<HTMLElement | null>;
  onClose: () => void;
}) {
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useLatestRef(onClose);
  const overlayPortalContainer = useOverlayPortalContainer();

  useEffect(() => {
    if (!active) return;

    const drawer = drawerRef.current;
    if (!drawer) return;

    restoreFocusRef.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    const initialFocusTarget = getFocusableElements(drawer)[0] ?? drawer;
    initialFocusTarget.focus();

    const isInActiveFocusScope = (target: EventTarget | null) =>
      containsNode(drawer, target) ||
      containsNode(overlayPortalContainer, target);

    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (containsNode(overlayPortalContainer, event.target)) return;

      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }

      if (event.key !== "Tab") return;

      const focusable = getFocusableElements(drawer);
      if (focusable.length === 0) {
        event.preventDefault();
        drawer.focus();
        return;
      }

      const firstElement = focusable[0];
      const lastElement = focusable[focusable.length - 1];
      const activeElement = document.activeElement;

      if (isInActiveFocusScope(activeElement)) {
        if (event.shiftKey && activeElement === firstElement) {
          event.preventDefault();
          lastElement.focus();
          return;
        }

        if (!event.shiftKey && activeElement === lastElement) {
          event.preventDefault();
          firstElement.focus();
        }
        return;
      }

      if (!drawer.contains(activeElement)) {
        event.preventDefault();
        firstElement.focus();
      }
    };

    const handleFocusIn = (event: FocusEvent) => {
      if (isInActiveFocusScope(event.target)) return;

      const focusTarget = getFocusableElements(drawer)[0] ?? drawer;
      focusTarget.focus();
    };

    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("focusin", handleFocusIn);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("focusin", handleFocusIn);

      const restoreFocusTarget = restoreFocusRef.current;
      restoreFocusRef.current = null;
      if (restoreFocusTarget?.isConnected) {
        restoreFocusTarget.focus();
      }
    };
  }, [active, drawerRef, onCloseRef, overlayPortalContainer]);
}

export function WorkspaceMobileDrawer({
  children,
  className,
  closeLabel,
  isDesktop,
  mobileChrome,
  onClose,
  open,
  side,
  title,
  titleId,
}: WorkspaceMobileDrawerProps) {
  const drawerRef = useRef<HTMLElement | null>(null);
  const active = !isDesktop && open;
  const closedOnMobile = !isDesktop && !open;
  const close = useCallback(() => {
    onClose();
  }, [onClose]);

  useWorkspaceMobileDrawerFocus({
    active,
    drawerRef,
    onClose: close,
  });

  return (
    <aside
      ref={drawerRef}
      role={active ? "dialog" : undefined}
      aria-modal={active ? true : undefined}
      aria-labelledby={active ? titleId : undefined}
      tabIndex={active ? -1 : undefined}
      {...getInertProps(closedOnMobile)}
      className={cn(
        "fixed inset-y-0 z-50 flex h-full min-w-0 shrink-0 flex-col overflow-hidden shadow-xl transition-transform duration-300 lg:relative lg:inset-auto lg:z-20 lg:w-auto lg:max-w-none lg:translate-x-0 lg:shadow-none lg:backdrop-blur-xl",
        side === "left" && "left-0 border-r",
        side === "right" && "right-0 border-l",
        active
          ? "translate-x-0"
          : side === "left"
            ? "-translate-x-full"
            : "translate-x-full",
        className,
      )}
    >
      <WorkspaceMobileDrawerChrome
        closeLabel={closeLabel}
        mode={mobileChrome}
        onClose={close}
        title={title}
        titleId={titleId}
      />
      {children}
    </aside>
  );
}

function WorkspaceMobileDrawerChrome({
  closeLabel,
  mode,
  onClose,
  title,
  titleId,
}: {
  closeLabel: string;
  mode: WorkspaceMobileDrawerChrome;
  onClose: () => void;
  title: ReactNode;
  titleId: string;
}) {
  if (mode === "header") {
    return (
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 lg:hidden">
        <h2 id={titleId} className="text-sm font-semibold text-slate-900">
          {title}
        </h2>
        <CloseDrawerButton closeLabel={closeLabel} onClose={onClose} />
      </div>
    );
  }

  return (
    <>
      <h2 id={titleId} className="sr-only">
        {title}
      </h2>
      {mode === "floating" && (
        <CloseDrawerButton
          closeLabel={closeLabel}
          onClose={onClose}
          className="absolute right-3 top-3 z-30 lg:hidden"
        />
      )}
    </>
  );
}

function CloseDrawerButton({
  className,
  closeLabel,
  onClose,
}: {
  className?: string;
  closeLabel: string;
  onClose: () => void;
}) {
  return (
    <Button
      variant="ghost"
      size="icon"
      title={closeLabel}
      aria-label={closeLabel}
      onClick={onClose}
      className={className}
    >
      <X className="size-4" />
    </Button>
  );
}
