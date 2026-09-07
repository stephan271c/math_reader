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
  type WorkspacePanelWidths,
  type WorkspaceResizeTarget,
  workspaceGridStyle,
  workspaceLayoutCssVariables,
  writeWorkspaceLayoutStorage,
} from "@/sections/workspace/workspace-layout-model";

type ResizeState = {
  target: WorkspaceResizeTarget;
  pointerId: number;
  pointerTarget: HTMLButtonElement;
  startX: number;
  startLeftWidth: number;
  startRightWidth: number;
};

function eventMatchesResizePointer(
  event: PointerEvent,
  resizeState: ResizeState,
) {
  return event.pointerId === resizeState.pointerId;
}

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
  const livePanelWidthsRef = useRef({
    leftPanelWidth: DEFAULT_WORKSPACE_LAYOUT.leftPanelWidth,
    rightPanelWidth: DEFAULT_WORKSPACE_LAYOUT.rightPanelWidth,
  });
  const pendingAnimationFrameRef = useRef<number | null>(null);

  const applyWorkspaceCssVariables = useCallback(
    ({
      leftPanelCollapsed: nextLeftPanelCollapsed,
      leftPanelWidth: nextLeftPanelWidth,
      rightPanelWidth: nextRightPanelWidth,
    }: {
      leftPanelCollapsed: boolean;
      leftPanelWidth: number;
      rightPanelWidth: number;
    }) => {
      const workspace = workspaceRef.current;
      if (!workspace) return;

      const cssVariables = workspaceLayoutCssVariables({
        leftPanelCollapsed: nextLeftPanelCollapsed,
        leftPanelWidth: nextLeftPanelWidth,
        rightPanelWidth: nextRightPanelWidth,
      });
      workspace.style.setProperty(
        "--workspace-left-width",
        cssVariables["--workspace-left-width"],
      );
      workspace.style.setProperty(
        "--workspace-right-width",
        cssVariables["--workspace-right-width"],
      );
    },
    [],
  );

  const cancelPendingAnimationFrame = useCallback(() => {
    const pendingAnimationFrame = pendingAnimationFrameRef.current;
    if (pendingAnimationFrame === null) return;

    window.cancelAnimationFrame(pendingAnimationFrame);
    pendingAnimationFrameRef.current = null;
  }, []);

  const scheduleLivePanelWidthUpdate = useCallback(
    (nextWidths: WorkspacePanelWidths) => {
      livePanelWidthsRef.current = nextWidths;

      if (pendingAnimationFrameRef.current !== null) return;

      pendingAnimationFrameRef.current = window.requestAnimationFrame(() => {
        pendingAnimationFrameRef.current = null;
        const liveWidths = livePanelWidthsRef.current;
        applyWorkspaceCssVariables({
          leftPanelCollapsed,
          leftPanelWidth: liveWidths.leftPanelWidth,
          rightPanelWidth: liveWidths.rightPanelWidth,
        });
      });
    },
    [applyWorkspaceCssVariables, leftPanelCollapsed],
  );

  const releasePointerCapture = useCallback((resizeState: ResizeState) => {
    if (!resizeState.pointerTarget.hasPointerCapture?.(resizeState.pointerId)) {
      return;
    }

    resizeState.pointerTarget.releasePointerCapture(resizeState.pointerId);
  }, []);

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
    // Read persisted browser state after hydration so the first client render matches SSR.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setLeftPanelWidth(storedLayout.leftPanelWidth);
    setRightPanelWidth(storedLayout.rightPanelWidth);
    setLeftPanelCollapsed(storedLayout.leftPanelCollapsed);
    setLayoutStorageLoaded(true);
  }, []);

  useEffect(() => {
    livePanelWidthsRef.current = { leftPanelWidth, rightPanelWidth };
  }, [leftPanelWidth, rightPanelWidth]);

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
    // Measure the committed workspace before clamping its persisted panel widths.
    // eslint-disable-next-line react-hooks/set-state-in-effect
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
      if (!eventMatchesResizePointer(event, resizeState)) return;

      const nextWidths = resizeWorkspacePanelFromPointer({
        currentX: event.clientX,
        leftPanelCollapsed,
        startLeftWidth: resizeState.startLeftWidth,
        startRightWidth: resizeState.startRightWidth,
        startX: resizeState.startX,
        target: resizeState.target,
        workspaceWidth: getWorkspaceWidth(),
      });

      scheduleLivePanelWidthUpdate(nextWidths);
    };

    const handlePointerUp = (event: PointerEvent) => {
      const resizeState = resizeStateRef.current;
      if (!resizeState) return;
      if (!eventMatchesResizePointer(event, resizeState)) return;

      const nextWidths = livePanelWidthsRef.current;

      releasePointerCapture(resizeState);
      cancelPendingAnimationFrame();
      applyWorkspaceCssVariables({
        leftPanelCollapsed,
        leftPanelWidth: nextWidths.leftPanelWidth,
        rightPanelWidth: nextWidths.rightPanelWidth,
      });
      setLeftPanelWidth(nextWidths.leftPanelWidth);
      setRightPanelWidth(nextWidths.rightPanelWidth);
      setResizingTarget(null);
      resizeStateRef.current = null;
    };

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("pointercancel", handlePointerUp);

    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("pointercancel", handlePointerUp);
      const resizeState = resizeStateRef.current;
      if (resizeState) {
        releasePointerCapture(resizeState);
      }
      cancelPendingAnimationFrame();
    };
  }, [
    applyWorkspaceCssVariables,
    cancelPendingAnimationFrame,
    getWorkspaceWidth,
    leftPanelCollapsed,
    releasePointerCapture,
    resizingTarget,
    scheduleLivePanelWidthUpdate,
  ]);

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
      if (resizeStateRef.current !== null) {
        return;
      }

      event.currentTarget.setPointerCapture(event.pointerId);
      resizeStateRef.current = {
        target,
        pointerId: event.pointerId,
        pointerTarget: event.currentTarget,
        startX: event.clientX,
        startLeftWidth: leftPanelWidth,
        startRightWidth: rightPanelWidth,
      };
      livePanelWidthsRef.current = { leftPanelWidth, rightPanelWidth };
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

  const workspaceStyle = workspaceGridStyle({
    leftPanelCollapsed,
    leftPanelWidth,
    rightPanelWidth,
  });

  return {
    adjustLeftPanelWidth,
    adjustRightPanelWidth,
    leftPanelCollapsed,
    resizingTarget,
    setLeftPanelCollapsed,
    startResize,
    workspaceRef,
    workspaceStyle,
  };
}
