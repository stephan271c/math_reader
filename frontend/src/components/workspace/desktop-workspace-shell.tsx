"use client";

import type {
  KeyboardEvent,
  PointerEvent as ReactPointerEvent,
  ReactNode,
} from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

import { Button } from "@/components/ui/button";
import { ResizeHandle } from "@/components/workspace/resize-handle";
import {
  WORKSPACE_RESIZE_STEP,
  type WorkspaceResizeTarget,
} from "@/components/workspace/workspace-layout-model";
import { cn } from "@/lib/utils";

interface DesktopWorkspaceShellProps {
  center: ReactNode;
  chatPanel: ReactNode;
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

export function DesktopWorkspaceShell(props: DesktopWorkspaceShellProps) {
  return (
    <>
      <aside className="relative z-20 hidden h-full min-w-0 shrink-0 overflow-hidden border-r border-white/70 bg-white/78 backdrop-blur-xl lg:flex">
        {props.leftPanelCollapsed ? (
          <div className="flex h-full w-full flex-col items-center border-r border-white/40 bg-white/90 py-3">
            <Button
              variant="ghost"
              size="icon"
              title="Open navigation panel"
              aria-label="Open navigation panel"
              onClick={props.onExpandNavigation}
            >
              <PanelLeftOpen className="size-4" />
            </Button>
          </div>
        ) : (
          <>
            {props.navigation}
            <Button
              variant="ghost"
              size="icon"
              title="Collapse navigation panel"
              aria-label="Collapse navigation panel"
              onClick={props.onCollapseNavigation}
              className="absolute right-2 top-3 z-30 size-8 bg-white/85 shadow-sm hover:bg-white"
            >
              <PanelLeftClose className="size-4" />
            </Button>
          </>
        )}
      </aside>

      <div className="relative z-10 flex min-w-0 flex-1 flex-col transform overflow-hidden">
        {!props.leftPanelCollapsed && (
          <ResizeHandle
            label="Resize navigation panel"
            active={props.resizingTarget === "left"}
            onPointerDown={(event) => props.onStartResize("left", event)}
            onKeyDown={(event) =>
              handleLeftResizeKeyDown(event, props.onAdjustLeftPanelWidth)
            }
          />
        )}

        <main className="min-h-0 min-w-0 flex-1">
          <div className="h-full min-h-0 min-w-0">{props.center}</div>
        </main>
      </div>

      <aside
        className={cn(
          "relative z-20 hidden h-full min-w-0 shrink-0 border-l border-white/70 bg-white/82 backdrop-blur-xl lg:flex",
        )}
      >
        <ResizeHandle
          label="Resize chat panel"
          active={props.resizingTarget === "right"}
          onPointerDown={(event) => props.onStartResize("right", event)}
          onKeyDown={(event) =>
            handleRightResizeKeyDown(event, props.onAdjustRightPanelWidth)
          }
        />
        {props.chatPanel}
      </aside>
    </>
  );
}
