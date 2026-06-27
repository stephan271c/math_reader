"use client";

import {
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useState,
} from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

import { Button } from "@/components/ui/button";
import { MobileWorkspaceHeader } from "@/components/workspace/mobile-workspace-shell";
import { ResizeHandle } from "@/components/workspace/resize-handle";
import { WorkspaceMobileDrawer } from "@/components/workspace/workspace-mobile-drawer";
import {
  type ActiveMobilePanel,
  WORKSPACE_RESIZE_STEP,
  type WorkspaceResizeTarget,
} from "@/components/workspace/workspace-layout-model";
import { cn } from "@/lib/utils";

interface ReaderWorkspaceShellProps {
  activeMobilePanel: ActiveMobilePanel;
  activeDocumentLabel: string;
  activeProjectLabel: string;
  center: ReactNode;
  chat: ReactNode;
  leftPanelCollapsed: boolean;
  navigation: ReactNode;
  resizingTarget: WorkspaceResizeTarget | null;
  onAdjustLeftPanelWidth: (delta: number) => void;
  onAdjustRightPanelWidth: (delta: number) => void;
  onActiveMobilePanelChange: (panel: ActiveMobilePanel) => void;
  onCollapseNavigation: () => void;
  onExpandNavigation: () => void;
  onStartResize: (
    target: WorkspaceResizeTarget,
    event: ReactPointerEvent<HTMLButtonElement>,
  ) => void;
}

const DESKTOP_MEDIA_QUERY = "(min-width: 1024px)";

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
  activeMobilePanel,
  activeDocumentLabel,
  activeProjectLabel,
  center,
  chat,
  leftPanelCollapsed,
  navigation,
  resizingTarget,
  onAdjustLeftPanelWidth,
  onAdjustRightPanelWidth,
  onActiveMobilePanelChange,
  onCollapseNavigation,
  onExpandNavigation,
  onStartResize,
}: ReaderWorkspaceShellProps) {
  const isDesktop = useIsDesktopViewport();
  const activeMobileDrawer = isDesktop ? null : activeMobilePanel;
  const navigationDrawerActive = activeMobileDrawer === "navigation";
  const chatDrawerActive = activeMobileDrawer === "chat";
  const mobileDrawerOpen = activeMobileDrawer !== null;
  const backgroundInert = activeMobileDrawer !== null;
  const desktopOnlyControlProps = getInertProps(!isDesktop);

  const closeMobileDrawers = useCallback(() => {
    onActiveMobilePanelChange(null);
  }, [onActiveMobilePanelChange]);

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
          onOpenChat={() => onActiveMobilePanelChange("chat")}
          onOpenNavigation={() => onActiveMobilePanelChange("navigation")}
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

      <WorkspaceMobileDrawer
        closeLabel="Close navigation panel"
        isDesktop={isDesktop}
        mobileChrome="header"
        onClose={closeMobileDrawers}
        open={navigationDrawerActive}
        side="left"
        title="Navigation"
        titleId="reader-navigation-title"
        className="w-[92vw] max-w-md border-white/70 bg-white/95 lg:bg-white/78"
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
      </WorkspaceMobileDrawer>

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

      <WorkspaceMobileDrawer
        closeLabel="Close chat panel"
        isDesktop={isDesktop}
        mobileChrome="floating"
        onClose={closeMobileDrawers}
        open={chatDrawerActive}
        side="right"
        title="Chat"
        titleId="reader-chat-title"
        className="w-[96vw] max-w-xl border-white/70 bg-white/95 lg:bg-white/82"
      >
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
      </WorkspaceMobileDrawer>
    </>
  );
}
