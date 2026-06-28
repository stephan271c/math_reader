"use client";

import {
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

import { Button } from "@/components/ui/button";
import { ResizeHandle } from "@/sections/workspace/resize-handle";
import {
  WORKSPACE_RESIZE_STEP,
  type WorkspaceResizeTarget,
} from "@/sections/workspace/workspace-layout-model";
import { cn } from "@/lib/utils";

interface ReaderWorkspaceShellProps {
  center: ReactNode;
  chat: ReactNode;
  leftPanelCollapsed: boolean;
  navigation: ReactNode;
  resizingTarget: WorkspaceResizeTarget | null;
  onAdjustLeftPanelWidth: (delta: number) => void;
  onAdjustRightPanelWidth: (delta: number) => void;
  onCollapseNavigation: () => void;
  onExpandNavigation: () => void;
  onStartResize: (
    target: WorkspaceResizeTarget,
    event: ReactPointerEvent<HTMLButtonElement>,
  ) => void;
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
  center,
  chat,
  leftPanelCollapsed,
  navigation,
  resizingTarget,
  onAdjustLeftPanelWidth,
  onAdjustRightPanelWidth,
  onCollapseNavigation,
  onExpandNavigation,
  onStartResize,
}: ReaderWorkspaceShellProps) {
  return (
    <>
      <aside
        className={cn(
          "relative z-20 flex h-full min-w-0 flex-col overflow-hidden border-r border-white/70 bg-white/78 backdrop-blur-xl",
          leftPanelCollapsed && "items-center bg-white/90 py-3",
        )}
      >
        {leftPanelCollapsed && (
          <Button
            variant="ghost"
            size="icon"
            title="Open navigation panel"
            aria-label="Open navigation panel"
            onClick={onExpandNavigation}
          >
            <PanelLeftOpen className="size-4" />
          </Button>
        )}

        <div className={cn("min-h-0 flex-1", leftPanelCollapsed && "hidden")}>
          {navigation}
        </div>

        {!leftPanelCollapsed && (
          <Button
            variant="ghost"
            size="icon"
            title="Collapse navigation panel"
            aria-label="Collapse navigation panel"
            onClick={onCollapseNavigation}
            className="absolute right-2 top-3 z-30 flex size-8 bg-white/85 shadow-sm hover:bg-white"
          >
            <PanelLeftClose className="size-4" />
          </Button>
        )}
      </aside>

      <div className="relative z-10 flex min-w-0 flex-col overflow-hidden">
        {!leftPanelCollapsed && (
          <ResizeHandle
            label="Resize navigation panel"
            active={resizingTarget === "left"}
            onPointerDown={(event) => onStartResize("left", event)}
            onKeyDown={(event) =>
              handleLeftResizeKeyDown(event, onAdjustLeftPanelWidth)
            }
          />
        )}

        <main className="min-h-0 min-w-0 flex-1">
          <div className="h-full min-h-0 min-w-0">{center}</div>
        </main>
      </div>

      <aside className="relative z-20 flex h-full min-w-0 flex-col overflow-hidden border-l border-white/70 bg-white/82 backdrop-blur-xl">
        <ResizeHandle
          label="Resize chat panel"
          active={resizingTarget === "right"}
          onPointerDown={(event) => onStartResize("right", event)}
          onKeyDown={(event) =>
            handleRightResizeKeyDown(event, onAdjustRightPanelWidth)
          }
        />
        {chat}
      </aside>
    </>
  );
}
