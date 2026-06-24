"use client";

import {
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  clampWorkspacePanelWidths,
  DEFAULT_WORKSPACE_LAYOUT,
  readWorkspaceLayoutStorage,
  resizeLeftPanelWidth,
  resizeRightPanelWidth,
  resizeWorkspacePanelFromPointer,
  type WorkspaceResizeTarget,
  workspaceGridTemplateColumns,
  writeWorkspaceLayoutStorage,
} from "@/components/workspace/workspace-layout-model";

type ResizeState = {
  target: WorkspaceResizeTarget;
  startX: number;
  startLeftWidth: number;
  startRightWidth: number;
};

export function useResizableWorkspaceLayout() {
  const [leftPanelWidth, setLeftPanelWidth] = useState(
    DEFAULT_WORKSPACE_LAYOUT.leftPanelWidth,
  );
  const [rightPanelWidth, setRightPanelWidth] = useState(
    DEFAULT_WORKSPACE_LAYOUT.rightPanelWidth,
  );
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(
    DEFAULT_WORKSPACE_LAYOUT.leftPanelCollapsed,
  );
  const [layoutStorageLoaded, setLayoutStorageLoaded] = useState(false);
  const [resizingTarget, setResizingTarget] =
    useState<WorkspaceResizeTarget | null>(null);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const resizeStateRef = useRef<ResizeState | null>(null);

  const getWorkspaceWidth = useCallback(() => {
    return (
      workspaceRef.current?.getBoundingClientRect().width ??
      (typeof window === "undefined" ? 0 : window.innerWidth)
    );
  }, []);

  const clampPanelWidthsToWorkspace = useCallback(() => {
    const workspaceWidth = getWorkspaceWidth();
    if (!workspaceWidth) return;

    const { leftPanelWidth: nextLeftWidth, rightPanelWidth: nextRightWidth } =
      clampWorkspacePanelWidths({
        leftPanelCollapsed,
        leftPanelWidth,
        rightPanelWidth,
        workspaceWidth,
      });

    if (nextRightWidth !== rightPanelWidth) {
      setRightPanelWidth(nextRightWidth);
    }
    if (nextLeftWidth !== leftPanelWidth) {
      setLeftPanelWidth(nextLeftWidth);
    }
  }, [getWorkspaceWidth, leftPanelCollapsed, leftPanelWidth, rightPanelWidth]);

  useEffect(() => {
    const storedLayout = readWorkspaceLayoutStorage(
      typeof window === "undefined" ? null : window.localStorage,
    );
    setLeftPanelWidth(storedLayout.leftPanelWidth);
    setRightPanelWidth(storedLayout.rightPanelWidth);
    setLeftPanelCollapsed(storedLayout.leftPanelCollapsed);
    setLayoutStorageLoaded(true);
  }, []);

  useEffect(() => {
    if (!layoutStorageLoaded) return;
    writeWorkspaceLayoutStorage(window.localStorage, {
      leftPanelCollapsed,
      leftPanelWidth,
      rightPanelWidth,
    });
  }, [
    layoutStorageLoaded,
    leftPanelCollapsed,
    leftPanelWidth,
    rightPanelWidth,
  ]);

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

      const nextWidths = resizeWorkspacePanelFromPointer({
        currentX: event.clientX,
        leftPanelCollapsed,
        startLeftWidth: resizeState.startLeftWidth,
        startRightWidth: resizeState.startRightWidth,
        startX: resizeState.startX,
        target: resizeState.target,
        workspaceWidth: getWorkspaceWidth(),
      });

      if (resizeState.target === "left") {
        setLeftPanelWidth(nextWidths.leftPanelWidth);
      } else {
        setRightPanelWidth(nextWidths.rightPanelWidth);
      }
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
  }, [getWorkspaceWidth, leftPanelCollapsed, resizingTarget]);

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
    (
      target: WorkspaceResizeTarget,
      event: ReactPointerEvent<HTMLButtonElement>,
    ) => {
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
        resizeLeftPanelWidth({
          currentLeftPanelWidth: current,
          delta,
          rightPanelWidth,
          workspaceWidth: getWorkspaceWidth(),
        }),
      );
    },
    [getWorkspaceWidth, rightPanelWidth],
  );

  const adjustRightPanelWidth = useCallback(
    (delta: number) => {
      setRightPanelWidth((current) =>
        resizeRightPanelWidth({
          currentRightPanelWidth: current,
          delta,
          leftPanelCollapsed,
          leftPanelWidth,
          workspaceWidth: getWorkspaceWidth(),
        }),
      );
    },
    [getWorkspaceWidth, leftPanelCollapsed, leftPanelWidth],
  );

  const gridTemplateColumns = workspaceGridTemplateColumns({
    leftPanelCollapsed,
    leftPanelWidth,
    rightPanelWidth,
  });

  return {
    adjustLeftPanelWidth,
    adjustRightPanelWidth,
    gridTemplateColumns,
    leftPanelCollapsed,
    resizingTarget,
    setLeftPanelCollapsed,
    startResize,
    workspaceRef,
  };
}
