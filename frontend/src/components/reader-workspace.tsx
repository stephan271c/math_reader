"use client";

import dynamic from "next/dynamic";
import {
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  GripVertical,
  Menu,
  MessageSquareText,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";

import { ChatPanel } from "@/components/chat-panel";
import { NavigationSidebar } from "@/components/navigation-sidebar";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";
import { cn } from "@/lib/utils";

const LEFT_PANEL_DEFAULT = 320;
const LEFT_PANEL_MIN = 260;
const LEFT_PANEL_MAX = 460;
const LEFT_PANEL_COLLAPSED_WIDTH = 48;
const RIGHT_PANEL_DEFAULT = 420;
const RIGHT_PANEL_MIN = 320;
const RIGHT_PANEL_MAX = 620;
const CENTER_PANEL_MIN = 480;
const RESIZE_STEP = 16;

const STORAGE_KEYS = {
  leftWidth: "math-reader:left-panel-width",
  rightWidth: "math-reader:right-panel-width",
  leftCollapsed: "math-reader:left-panel-collapsed",
} as const;

const PdfViewerCenter = dynamic(
  () =>
    import("@/components/pdf-viewer-center").then((mod) => mod.PdfViewerCenter),
  {
    ssr: false,
    loading: () => <PdfViewerCenterLoading />,
  },
);

type ResizeTarget = "left" | "right";

type ResizeState = {
  target: ResizeTarget;
  startX: number;
  startLeftWidth: number;
  startRightWidth: number;
};

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function readStoredNumber(
  key: string,
  fallback: number,
  min: number,
  max: number,
) {
  if (typeof window === "undefined") return fallback;

  const stored = window.localStorage.getItem(key);
  if (!stored) return fallback;

  const parsed = Number(stored);
  if (!Number.isFinite(parsed)) return fallback;

  return clamp(parsed, min, max);
}

function readStoredBoolean(key: string, fallback: boolean) {
  if (typeof window === "undefined") return fallback;

  const stored = window.localStorage.getItem(key);
  if (stored === "true") return true;
  if (stored === "false") return false;

  return fallback;
}

function PdfViewerCenterLoading() {
  return (
    <div className="flex h-full w-full items-center justify-center rounded-[28px] border border-slate-200 bg-white shadow-[0_24px_60px_-30px_rgba(15,23,42,0.35)]">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200/50 border-t-slate-800" />
        <p className="text-sm font-medium tracking-tight text-slate-600">
          Loading workspace...
        </p>
      </div>
    </div>
  );
}

export function ReaderWorkspace() {
  const [leftMobileOpen, setLeftMobileOpen] = useState(false);
  const [chatMobileOpen, setChatMobileOpen] = useState(false);
  const [leftPanelWidth, setLeftPanelWidth] = useState(LEFT_PANEL_DEFAULT);
  const [rightPanelWidth, setRightPanelWidth] = useState(RIGHT_PANEL_DEFAULT);
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);
  const [layoutStorageLoaded, setLayoutStorageLoaded] = useState(false);
  const [resizingTarget, setResizingTarget] = useState<ResizeTarget | null>(
    null,
  );
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const resizeStateRef = useRef<ResizeState | null>(null);
  const { projects, projectId } = useProject();
  const { viewerState } = usePdfViewer();

  const activeProject = useMemo(
    () => projects.find((project) => project.id === projectId),
    [projectId, projects],
  );
  const activeDocument = viewerState.activeDocumentId
    ? (viewerState.documents?.[viewerState.activeDocumentId] ?? null)
    : null;

  const getWorkspaceWidth = useCallback(() => {
    return (
      workspaceRef.current?.getBoundingClientRect().width ??
      (typeof window === "undefined" ? 0 : window.innerWidth)
    );
  }, []);

  const getLeftMax = useCallback(
    (nextRightWidth = rightPanelWidth) => {
      const workspaceWidth = getWorkspaceWidth();
      if (!workspaceWidth) return LEFT_PANEL_MAX;

      return Math.max(
        LEFT_PANEL_MIN,
        Math.min(
          LEFT_PANEL_MAX,
          workspaceWidth - nextRightWidth - CENTER_PANEL_MIN,
        ),
      );
    },
    [getWorkspaceWidth, rightPanelWidth],
  );

  const getRightMax = useCallback(
    (nextLeftWidth = leftPanelWidth) => {
      const workspaceWidth = getWorkspaceWidth();
      if (!workspaceWidth) return RIGHT_PANEL_MAX;

      const leftColumnWidth = leftPanelCollapsed
        ? LEFT_PANEL_COLLAPSED_WIDTH
        : nextLeftWidth;

      return Math.max(
        RIGHT_PANEL_MIN,
        Math.min(
          RIGHT_PANEL_MAX,
          workspaceWidth - leftColumnWidth - CENTER_PANEL_MIN,
        ),
      );
    },
    [getWorkspaceWidth, leftPanelCollapsed, leftPanelWidth],
  );

  const clampPanelWidthsToWorkspace = useCallback(() => {
    const workspaceWidth = getWorkspaceWidth();
    if (!workspaceWidth) return;

    const rightMax = Math.max(
      RIGHT_PANEL_MIN,
      Math.min(
        RIGHT_PANEL_MAX,
        workspaceWidth -
          (leftPanelCollapsed ? LEFT_PANEL_COLLAPSED_WIDTH : leftPanelWidth) -
          CENTER_PANEL_MIN,
      ),
    );
    const nextRightWidth = clamp(rightPanelWidth, RIGHT_PANEL_MIN, rightMax);

    const leftMax = Math.max(
      LEFT_PANEL_MIN,
      Math.min(
        LEFT_PANEL_MAX,
        workspaceWidth - nextRightWidth - CENTER_PANEL_MIN,
      ),
    );
    const nextLeftWidth = clamp(leftPanelWidth, LEFT_PANEL_MIN, leftMax);

    if (nextRightWidth !== rightPanelWidth) {
      setRightPanelWidth(nextRightWidth);
    }
    if (nextLeftWidth !== leftPanelWidth) {
      setLeftPanelWidth(nextLeftWidth);
    }
  }, [getWorkspaceWidth, leftPanelCollapsed, leftPanelWidth, rightPanelWidth]);

  useEffect(() => {
    setLeftPanelWidth(
      readStoredNumber(
        STORAGE_KEYS.leftWidth,
        LEFT_PANEL_DEFAULT,
        LEFT_PANEL_MIN,
        LEFT_PANEL_MAX,
      ),
    );
    setRightPanelWidth(
      readStoredNumber(
        STORAGE_KEYS.rightWidth,
        RIGHT_PANEL_DEFAULT,
        RIGHT_PANEL_MIN,
        RIGHT_PANEL_MAX,
      ),
    );
    setLeftPanelCollapsed(readStoredBoolean(STORAGE_KEYS.leftCollapsed, false));
    setLayoutStorageLoaded(true);
  }, []);

  useEffect(() => {
    if (!layoutStorageLoaded) return;
    window.localStorage.setItem(STORAGE_KEYS.leftWidth, String(leftPanelWidth));
  }, [layoutStorageLoaded, leftPanelWidth]);

  useEffect(() => {
    if (!layoutStorageLoaded) return;
    window.localStorage.setItem(
      STORAGE_KEYS.rightWidth,
      String(rightPanelWidth),
    );
  }, [layoutStorageLoaded, rightPanelWidth]);

  useEffect(() => {
    if (!layoutStorageLoaded) return;
    window.localStorage.setItem(
      STORAGE_KEYS.leftCollapsed,
      String(leftPanelCollapsed),
    );
  }, [layoutStorageLoaded, leftPanelCollapsed]);

  useEffect(() => {
    if (!layoutStorageLoaded) return;
    clampPanelWidthsToWorkspace();

    window.addEventListener("resize", clampPanelWidthsToWorkspace);
    return () => {
      window.removeEventListener("resize", clampPanelWidthsToWorkspace);
    };
  }, [clampPanelWidthsToWorkspace, layoutStorageLoaded]);

  useEffect(() => {
    const handleFullscreenKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "F11") return;

      event.preventDefault();
      event.stopPropagation();
      event.stopImmediatePropagation();

      const workspace = workspaceRef.current;
      if (!workspace) return;

      if (document.fullscreenElement === workspace) {
        void document.exitFullscreen().catch(() => undefined);
        return;
      }

      void workspace.requestFullscreen().catch(() => undefined);
    };

    window.addEventListener("keydown", handleFullscreenKeyDown, {
      capture: true,
    });

    return () => {
      window.removeEventListener("keydown", handleFullscreenKeyDown, {
        capture: true,
      });
    };
  }, []);

  useEffect(() => {
    if (!resizingTarget) return;

    const handlePointerMove = (event: PointerEvent) => {
      const resizeState = resizeStateRef.current;
      if (!resizeState) return;

      const deltaX = event.clientX - resizeState.startX;

      if (resizeState.target === "left") {
        const nextWidth = clamp(
          resizeState.startLeftWidth + deltaX,
          LEFT_PANEL_MIN,
          getLeftMax(resizeState.startRightWidth),
        );
        setLeftPanelWidth(nextWidth);
        return;
      }

      const nextWidth = clamp(
        resizeState.startRightWidth - deltaX,
        RIGHT_PANEL_MIN,
        getRightMax(resizeState.startLeftWidth),
      );
      setRightPanelWidth(nextWidth);
    };

    const handlePointerUp = () => {
      resizeStateRef.current = null;
      setResizingTarget(null);
    };

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("pointercancel", handlePointerUp);

    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("pointercancel", handlePointerUp);
    };
  }, [getLeftMax, getRightMax, resizingTarget]);

  useEffect(() => {
    if (!resizingTarget) return;

    const previousCursor = document.body.style.cursor;
    const previousUserSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    return () => {
      document.body.style.cursor = previousCursor;
      document.body.style.userSelect = previousUserSelect;
    };
  }, [resizingTarget]);

  const startResize = useCallback(
    (target: ResizeTarget, event: ReactPointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      resizeStateRef.current = {
        target,
        startX: event.clientX,
        startLeftWidth: leftPanelWidth,
        startRightWidth: rightPanelWidth,
      };
      setResizingTarget(target);
    },
    [leftPanelWidth, rightPanelWidth],
  );

  const adjustLeftPanelWidth = useCallback(
    (delta: number) => {
      setLeftPanelWidth((current) =>
        clamp(current + delta, LEFT_PANEL_MIN, getLeftMax()),
      );
    },
    [getLeftMax],
  );

  const adjustRightPanelWidth = useCallback(
    (delta: number) => {
      setRightPanelWidth((current) =>
        clamp(current + delta, RIGHT_PANEL_MIN, getRightMax()),
      );
    },
    [getRightMax],
  );

  const setOverlayPortalRef = useCallback((element: HTMLDivElement | null) => {
    setOverlayPortalContainer(element);
  }, []);

  const gridTemplateColumns = leftPanelCollapsed
    ? `${LEFT_PANEL_COLLAPSED_WIDTH}px minmax(0, 1fr) ${rightPanelWidth}px`
    : `${leftPanelWidth}px minmax(0, 1fr) ${rightPanelWidth}px`;

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      <div
        ref={workspaceRef}
        data-testid="reader-workspace"
        className={cn(
          "flex h-screen w-full flex-col overflow-hidden bg-workspace-gradient text-slate-950 lg:grid",
          resizingTarget && "cursor-col-resize",
        )}
        style={{ gridTemplateColumns }}
      >
        <aside className="relative z-20 hidden h-full min-w-0 shrink-0 overflow-hidden border-r border-white/70 bg-white/78 backdrop-blur-xl lg:flex">
          {leftPanelCollapsed ? (
            <div className="flex h-full w-full flex-col items-center border-r border-white/40 bg-white/90 py-3">
              <Button
                variant="ghost"
                size="icon"
                title="Open navigation panel"
                aria-label="Open navigation panel"
                onClick={() => setLeftPanelCollapsed(false)}
              >
                <PanelLeftOpen className="size-4" />
              </Button>
            </div>
          ) : (
            <>
              <NavigationSidebar />
              <Button
                variant="ghost"
                size="icon"
                title="Collapse navigation panel"
                aria-label="Collapse navigation panel"
                onClick={() => setLeftPanelCollapsed(true)}
                className="absolute right-2 top-3 z-30 size-8 bg-white/85 shadow-sm hover:bg-white"
              >
                <PanelLeftClose className="size-4" />
              </Button>
            </>
          )}
        </aside>

        <div className="relative z-10 flex min-w-0 flex-1 flex-col transform overflow-hidden">
          {!leftPanelCollapsed && (
            <ResizeHandle
              label="Resize navigation panel"
              active={resizingTarget === "left"}
              onPointerDown={(event) => startResize("left", event)}
              onKeyDown={(event) => {
                if (event.key === "ArrowLeft") {
                  event.preventDefault();
                  adjustLeftPanelWidth(-RESIZE_STEP);
                }
                if (event.key === "ArrowRight") {
                  event.preventDefault();
                  adjustLeftPanelWidth(RESIZE_STEP);
                }
              }}
            />
          )}

          <div className="border-b border-white/70 bg-white/60 px-3 py-3 backdrop-blur lg:hidden">
            <div className="flex items-center justify-between gap-3">
              <Button
                variant="outline"
                size="icon"
                title="Open navigation panel"
                aria-label="Open navigation panel"
                onClick={() => setLeftMobileOpen(true)}
              >
                <Menu className="size-4" />
              </Button>

              <div className="min-w-0 flex-1 text-center">
                <p className="truncate text-xs font-semibold uppercase tracking-[0.22em] text-slate-500">
                  {activeProject?.name || "Math Reader"}
                </p>
                <p className="truncate text-sm font-semibold text-slate-900">
                  {activeDocument?.name || "PDF Workspace"}
                </p>
              </div>

              <Button
                variant="outline"
                size="icon"
                title="Open chat panel"
                aria-label="Open chat panel"
                onClick={() => setChatMobileOpen(true)}
              >
                <MessageSquareText className="size-4" />
              </Button>
            </div>
          </div>

          <main className="min-h-0 min-w-0 flex-1">
            <div className="h-full min-h-0 min-w-0">
              <PdfViewerCenter />
            </div>
          </main>
        </div>

        <aside
          className={cn(
            "relative z-20 hidden h-full min-w-0 shrink-0 border-l border-white/70 bg-white/82 backdrop-blur-xl lg:flex",
          )}
        >
          <ResizeHandle
            label="Resize chat panel"
            active={resizingTarget === "right"}
            onPointerDown={(event) => startResize("right", event)}
            onKeyDown={(event) => {
              if (event.key === "ArrowLeft") {
                event.preventDefault();
                adjustRightPanelWidth(RESIZE_STEP);
              }
              if (event.key === "ArrowRight") {
                event.preventDefault();
                adjustRightPanelWidth(-RESIZE_STEP);
              }
            }}
          />
          <ChatPanel />
        </aside>

        <Sheet open={leftMobileOpen} onOpenChange={setLeftMobileOpen}>
          <SheetContent
            side="left"
            className="flex w-[92vw] max-w-none flex-col p-0 sm:max-w-md"
          >
            <SheetHeader className="border-b border-slate-200">
              <SheetTitle>Navigation</SheetTitle>
            </SheetHeader>
            <div className="min-h-0 flex-1">
              <NavigationSidebar onNavigate={() => setLeftMobileOpen(false)} />
            </div>
          </SheetContent>
        </Sheet>

        <Sheet open={chatMobileOpen} onOpenChange={setChatMobileOpen}>
          <SheetContent
            side="right"
            className="flex w-[96vw] max-w-none flex-col p-0 sm:max-w-xl"
          >
            <SheetHeader className="sr-only">
              <SheetTitle>Chat</SheetTitle>
            </SheetHeader>
            <div className="min-h-0 flex-1">
              <ChatPanel />
            </div>
          </SheetContent>
        </Sheet>

        <div ref={setOverlayPortalRef} className="contents" />
      </div>
    </OverlayPortalContainerContext.Provider>
  );
}

function ResizeHandle(props: {
  active: boolean;
  label: string;
  onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => void;
  onKeyDown: (event: KeyboardEvent<HTMLButtonElement>) => void;
}) {
  return (
    <button
      type="button"
      role="separator"
      aria-label={props.label}
      aria-orientation="vertical"
      title={props.label}
      onPointerDown={props.onPointerDown}
      onKeyDown={props.onKeyDown}
      className={cn(
        "absolute top-0 z-30 hidden h-full w-3 cursor-col-resize items-center justify-center text-slate-400 outline-none transition-colors hover:bg-[#2F6868]/8 hover:text-[#2F6868] focus-visible:bg-[#2F6868]/10 focus-visible:text-[#2F6868] lg:flex",
        "-left-1.5",
        props.active && "bg-[#2F6868]/10 text-[#2F6868]",
      )}
    >
      <GripVertical className="size-4" />
    </button>
  );
}
