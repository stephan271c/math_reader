"use client";

import {
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { PanelLeftClose, PanelLeftOpen, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useOverlayPortalContainer } from "@/components/ui/overlay-portal";
import { MobileWorkspaceHeader } from "@/components/workspace/mobile-workspace-shell";
import { ResizeHandle } from "@/components/workspace/resize-handle";
import {
  WORKSPACE_RESIZE_STEP,
  type WorkspaceResizeTarget,
} from "@/components/workspace/workspace-layout-model";
import { cn } from "@/lib/utils";

interface ReaderWorkspaceShellProps {
  activeDocumentLabel: string;
  activeProjectLabel: string;
  center: ReactNode;
  chat: ReactNode;
  chatMobileOpen: boolean;
  leftPanelCollapsed: boolean;
  navigation: ReactNode;
  navigationMobileOpen: boolean;
  resizingTarget: WorkspaceResizeTarget | null;
  onAdjustLeftPanelWidth: (delta: number) => void;
  onAdjustRightPanelWidth: (delta: number) => void;
  onChatMobileOpenChange: (open: boolean) => void;
  onCollapseNavigation: () => void;
  onExpandNavigation: () => void;
  onNavigationMobileOpenChange: (open: boolean) => void;
  onStartResize: (
    target: WorkspaceResizeTarget,
    event: ReactPointerEvent<HTMLButtonElement>,
  ) => void;
}

const DESKTOP_MEDIA_QUERY = "(min-width: 1024px)";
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

function useIsDesktopViewport() {
  const [isDesktop, setIsDesktop] = useState(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    return window.matchMedia(DESKTOP_MEDIA_QUERY).matches;
  });

  useEffect(() => {
    if (!window.matchMedia) return;

    const mediaQuery = window.matchMedia(DESKTOP_MEDIA_QUERY);
    const update = () => setIsDesktop(mediaQuery.matches);

    update();
    mediaQuery.addEventListener("change", update);
    return () => {
      mediaQuery.removeEventListener("change", update);
    };
  }, []);

  return isDesktop;
}

function getInertProps(isInert: boolean) {
  return isInert ? { "aria-hidden": true, inert: true } : {};
}

function containsNode(container: HTMLElement | null, node: EventTarget | null) {
  return node instanceof Node && container?.contains(node) === true;
}

function handleLeftResizeKeyDown(
  event: KeyboardEvent<HTMLButtonElement>,
  onAdjustLeftPanelWidth: (delta: number) => void,
) {
  if (event.key === "ArrowLeft") {
    event.preventDefault();
    onAdjustLeftPanelWidth(-WORKSPACE_RESIZE_STEP);
  }
  if (event.key === "ArrowRight") {
    event.preventDefault();
    onAdjustLeftPanelWidth(WORKSPACE_RESIZE_STEP);
  }
}

function handleRightResizeKeyDown(
  event: KeyboardEvent<HTMLButtonElement>,
  onAdjustRightPanelWidth: (delta: number) => void,
) {
  if (event.key === "ArrowLeft") {
    event.preventDefault();
    onAdjustRightPanelWidth(WORKSPACE_RESIZE_STEP);
  }
  if (event.key === "ArrowRight") {
    event.preventDefault();
    onAdjustRightPanelWidth(-WORKSPACE_RESIZE_STEP);
  }
}

export function ReaderWorkspaceShell({
  activeDocumentLabel,
  activeProjectLabel,
  center,
  chat,
  chatMobileOpen,
  leftPanelCollapsed,
  navigation,
  navigationMobileOpen,
  resizingTarget,
  onAdjustLeftPanelWidth,
  onAdjustRightPanelWidth,
  onChatMobileOpenChange,
  onCollapseNavigation,
  onExpandNavigation,
  onNavigationMobileOpenChange,
  onStartResize,
}: ReaderWorkspaceShellProps) {
  const navigationDrawerRef = useRef<HTMLElement | null>(null);
  const chatDrawerRef = useRef<HTMLElement | null>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const overlayPortalContainer = useOverlayPortalContainer();
  const isDesktop = useIsDesktopViewport();
  const activeMobileDrawer = !isDesktop
    ? chatMobileOpen
      ? "chat"
      : navigationMobileOpen
        ? "navigation"
        : null
    : null;
  const navigationDrawerActive = activeMobileDrawer === "navigation";
  const chatDrawerActive = activeMobileDrawer === "chat";
  const mobileDrawerOpen = activeMobileDrawer !== null;
  const backgroundInert = activeMobileDrawer !== null;
  const navigationClosedOnMobile = !isDesktop && !navigationDrawerActive;
  const chatClosedOnMobile = !isDesktop && !chatDrawerActive;
  const desktopOnlyControlProps = getInertProps(!isDesktop);

  const closeMobileDrawers = useCallback(() => {
    onNavigationMobileOpenChange(false);
    onChatMobileOpenChange(false);
  }, [onChatMobileOpenChange, onNavigationMobileOpenChange]);

  const setNavigationMobileOpen = useCallback(
    (open: boolean) => {
      if (open) onChatMobileOpenChange(false);
      onNavigationMobileOpenChange(open);
    },
    [onChatMobileOpenChange, onNavigationMobileOpenChange],
  );

  const setChatMobileOpen = useCallback(
    (open: boolean) => {
      if (open) onNavigationMobileOpenChange(false);
      onChatMobileOpenChange(open);
    },
    [onChatMobileOpenChange, onNavigationMobileOpenChange],
  );

  useEffect(() => {
    if (!activeMobileDrawer) return;

    const drawer =
      activeMobileDrawer === "navigation"
        ? navigationDrawerRef.current
        : chatDrawerRef.current;
    if (!drawer) return;

    restoreFocusRef.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    const focusableElements = getFocusableElements(drawer);
    const initialFocusTarget = focusableElements[0] ?? drawer;
    initialFocusTarget.focus();

    const isInActiveFocusScope = (target: EventTarget | null) =>
      containsNode(drawer, target) ||
      containsNode(overlayPortalContainer, target);

    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (containsNode(overlayPortalContainer, event.target)) return;

      if (event.key === "Escape") {
        event.preventDefault();
        if (activeMobileDrawer === "chat") {
          onChatMobileOpenChange(false);
          return;
        }
        onNavigationMobileOpenChange(false);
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

      const focusable = getFocusableElements(drawer);
      const focusTarget = focusable[0] ?? drawer;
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
  }, [
    activeMobileDrawer,
    onChatMobileOpenChange,
    onNavigationMobileOpenChange,
    overlayPortalContainer,
  ]);

  return (
    <>
      <div
        data-testid="mobile-workspace-header-slot"
        className="lg:hidden"
        {...getInertProps(backgroundInert)}
      >
        <MobileWorkspaceHeader
          activeDocumentLabel={activeDocumentLabel}
          activeProjectLabel={activeProjectLabel}
          onOpenChat={() => setChatMobileOpen(true)}
          onOpenNavigation={() => setNavigationMobileOpen(true)}
        />
      </div>

      {mobileDrawerOpen && (
        <div
          aria-hidden="true"
          data-testid="workspace-drawer-backdrop"
          className="fixed inset-0 z-40 bg-black/60 lg:hidden"
          onClick={closeMobileDrawers}
        />
      )}

      <aside
        ref={navigationDrawerRef}
        role={navigationDrawerActive ? "dialog" : undefined}
        aria-modal={navigationDrawerActive ? true : undefined}
        aria-labelledby={
          navigationDrawerActive ? "reader-navigation-title" : undefined
        }
        tabIndex={navigationDrawerActive ? -1 : undefined}
        {...getInertProps(navigationClosedOnMobile)}
        className={cn(
          "fixed inset-y-0 left-0 z-50 flex h-full w-[92vw] max-w-md min-w-0 shrink-0 flex-col overflow-hidden border-r border-white/70 bg-white/95 shadow-xl transition-transform duration-300 lg:relative lg:inset-auto lg:z-20 lg:w-auto lg:max-w-none lg:translate-x-0 lg:bg-white/78 lg:shadow-none lg:backdrop-blur-xl",
          navigationDrawerActive ? "translate-x-0" : "-translate-x-full",
        )}
      >
        {leftPanelCollapsed && (
          <div
            className="hidden h-full w-full flex-col items-center border-r border-white/40 bg-white/90 py-3 lg:flex"
            {...desktopOnlyControlProps}
          >
            <Button
              variant="ghost"
              size="icon"
              title="Open navigation panel"
              aria-label="Open navigation panel"
              onClick={onExpandNavigation}
            >
              <PanelLeftOpen className="size-4" />
            </Button>
          </div>
        )}

        <div
          className={cn(
            "min-h-0 flex-1 flex-col",
            leftPanelCollapsed ? "flex lg:hidden" : "flex",
          )}
        >
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 lg:hidden">
            <h2
              id="reader-navigation-title"
              className="text-sm font-semibold text-slate-900"
            >
              Navigation
            </h2>
            <Button
              variant="ghost"
              size="icon"
              title="Close navigation panel"
              aria-label="Close navigation panel"
              onClick={() => setNavigationMobileOpen(false)}
            >
              <X className="size-4" />
            </Button>
          </div>

          <div className="min-h-0 flex-1">{navigation}</div>

          {!leftPanelCollapsed && (
            <Button
              variant="ghost"
              size="icon"
              title="Collapse navigation panel"
              aria-label="Collapse navigation panel"
              onClick={onCollapseNavigation}
              className="absolute right-2 top-3 z-30 hidden size-8 bg-white/85 shadow-sm hover:bg-white lg:flex"
              {...desktopOnlyControlProps}
            >
              <PanelLeftClose className="size-4" />
            </Button>
          )}
        </div>
      </aside>

      <div
        className="relative z-10 flex min-w-0 flex-1 flex-col transform overflow-hidden"
        {...getInertProps(backgroundInert)}
      >
        {!leftPanelCollapsed && (
          <div {...desktopOnlyControlProps}>
            <ResizeHandle
              label="Resize navigation panel"
              active={resizingTarget === "left"}
              onPointerDown={(event) => onStartResize("left", event)}
              onKeyDown={(event) =>
                handleLeftResizeKeyDown(event, onAdjustLeftPanelWidth)
              }
            />
          </div>
        )}

        <main className="min-h-0 min-w-0 flex-1">
          <div className="h-full min-h-0 min-w-0">{center}</div>
        </main>
      </div>

      <aside
        ref={chatDrawerRef}
        role={chatDrawerActive ? "dialog" : undefined}
        aria-modal={chatDrawerActive ? true : undefined}
        aria-labelledby={chatDrawerActive ? "reader-chat-title" : undefined}
        tabIndex={chatDrawerActive ? -1 : undefined}
        {...getInertProps(chatClosedOnMobile)}
        className={cn(
          "fixed inset-y-0 right-0 z-50 flex h-full w-[96vw] max-w-xl min-w-0 shrink-0 flex-col overflow-hidden border-l border-white/70 bg-white/95 shadow-xl transition-transform duration-300 lg:relative lg:inset-auto lg:z-20 lg:w-auto lg:max-w-none lg:translate-x-0 lg:bg-white/82 lg:shadow-none lg:backdrop-blur-xl",
          chatDrawerActive ? "translate-x-0" : "translate-x-full",
        )}
      >
        <h2 id="reader-chat-title" className="sr-only">
          Chat
        </h2>
        <Button
          variant="ghost"
          size="icon"
          title="Close chat panel"
          aria-label="Close chat panel"
          onClick={() => setChatMobileOpen(false)}
          className="absolute right-3 top-3 z-30 lg:hidden"
        >
          <X className="size-4" />
        </Button>
        <div {...desktopOnlyControlProps}>
          <ResizeHandle
            label="Resize chat panel"
            active={resizingTarget === "right"}
            onPointerDown={(event) => onStartResize("right", event)}
            onKeyDown={(event) =>
              handleRightResizeKeyDown(event, onAdjustRightPanelWidth)
            }
          />
        </div>
        {chat}
      </aside>
    </>
  );
}
