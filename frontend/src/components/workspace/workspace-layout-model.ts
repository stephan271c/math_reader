const LEFT_PANEL_DEFAULT = 320;
const LEFT_PANEL_MIN = 260;
const LEFT_PANEL_MAX = 460;
const LEFT_PANEL_COLLAPSED_WIDTH = 48;
const RIGHT_PANEL_DEFAULT = 420;
const RIGHT_PANEL_MIN = 320;
const RIGHT_PANEL_MAX = 620;
const CENTER_PANEL_MIN = 480;

export const WORKSPACE_RESIZE_STEP = 16;
export const WORKSPACE_GRID_TEMPLATE_COLUMNS =
  "var(--workspace-left-width) minmax(0, 1fr) var(--workspace-right-width)";

export const WORKSPACE_LAYOUT_STORAGE_KEYS = {
  leftWidth: "math-reader:left-panel-width",
  rightWidth: "math-reader:right-panel-width",
  leftCollapsed: "math-reader:left-panel-collapsed",
} as const;

export type WorkspaceResizeTarget = "left" | "right";
export type ActiveMobilePanel = "navigation" | "chat" | null;

export type WorkspacePanelWidths = {
  leftPanelWidth: number;
  rightPanelWidth: number;
};

export type WorkspaceLayoutSnapshot = WorkspacePanelWidths & {
  leftPanelCollapsed: boolean;
};

export type WorkspaceLayoutCssVariables = {
  "--workspace-left-width": string;
  "--workspace-right-width": string;
};

export type WorkspaceLayoutStyle = WorkspaceLayoutCssVariables & {
  gridTemplateColumns: string;
};

export const DEFAULT_WORKSPACE_LAYOUT: WorkspaceLayoutSnapshot = {
  leftPanelCollapsed: false,
  leftPanelWidth: LEFT_PANEL_DEFAULT,
  rightPanelWidth: RIGHT_PANEL_DEFAULT,
};

function clampNumber(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function readStoredNumber(
  storage: Pick<Storage, "getItem"> | null | undefined,
  key: string,
  fallback: number,
  min: number,
  max: number,
) {
  if (!storage) return fallback;

  const stored = storage.getItem(key);
  if (!stored) return fallback;

  const parsed = Number(stored);
  if (!Number.isFinite(parsed)) return fallback;

  return clampNumber(parsed, min, max);
}

function readStoredBoolean(
  storage: Pick<Storage, "getItem"> | null | undefined,
  key: string,
  fallback: boolean,
) {
  if (!storage) return fallback;

  const stored = storage.getItem(key);
  if (stored === "true") return true;
  if (stored === "false") return false;

  return fallback;
}

export function readWorkspaceLayoutStorage(
  storage: Pick<Storage, "getItem"> | null | undefined,
): WorkspaceLayoutSnapshot {
  return {
    leftPanelWidth: readStoredNumber(
      storage,
      WORKSPACE_LAYOUT_STORAGE_KEYS.leftWidth,
      LEFT_PANEL_DEFAULT,
      LEFT_PANEL_MIN,
      LEFT_PANEL_MAX,
    ),
    rightPanelWidth: readStoredNumber(
      storage,
      WORKSPACE_LAYOUT_STORAGE_KEYS.rightWidth,
      RIGHT_PANEL_DEFAULT,
      RIGHT_PANEL_MIN,
      RIGHT_PANEL_MAX,
    ),
    leftPanelCollapsed: readStoredBoolean(
      storage,
      WORKSPACE_LAYOUT_STORAGE_KEYS.leftCollapsed,
      false,
    ),
  };
}

export function writeWorkspaceLayoutStorage(
  storage: Pick<Storage, "setItem">,
  layout: WorkspaceLayoutSnapshot,
) {
  storage.setItem(
    WORKSPACE_LAYOUT_STORAGE_KEYS.leftWidth,
    String(layout.leftPanelWidth),
  );
  storage.setItem(
    WORKSPACE_LAYOUT_STORAGE_KEYS.rightWidth,
    String(layout.rightPanelWidth),
  );
  storage.setItem(
    WORKSPACE_LAYOUT_STORAGE_KEYS.leftCollapsed,
    String(layout.leftPanelCollapsed),
  );
}

export function workspaceLeftPanelMax(
  workspaceWidth: number,
  nextRightWidth: number,
) {
  if (!workspaceWidth) return LEFT_PANEL_MAX;

  return Math.max(
    LEFT_PANEL_MIN,
    Math.min(
      LEFT_PANEL_MAX,
      workspaceWidth - nextRightWidth - CENTER_PANEL_MIN,
    ),
  );
}

export function workspaceRightPanelMax(
  workspaceWidth: number,
  nextLeftWidth: number,
  leftPanelCollapsed: boolean,
) {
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
}

export function clampWorkspacePanelWidths({
  leftPanelCollapsed,
  leftPanelWidth,
  rightPanelWidth,
  workspaceWidth,
}: WorkspaceLayoutSnapshot & { workspaceWidth: number }): WorkspacePanelWidths {
  if (!workspaceWidth) {
    return { leftPanelWidth, rightPanelWidth };
  }

  const nextRightWidth = clampNumber(
    rightPanelWidth,
    RIGHT_PANEL_MIN,
    workspaceRightPanelMax(workspaceWidth, leftPanelWidth, leftPanelCollapsed),
  );
  const nextLeftWidth = clampNumber(
    leftPanelWidth,
    LEFT_PANEL_MIN,
    workspaceLeftPanelMax(workspaceWidth, nextRightWidth),
  );

  return {
    leftPanelWidth: nextLeftWidth,
    rightPanelWidth: nextRightWidth,
  };
}

export function resizeLeftPanelWidth({
  currentLeftPanelWidth,
  delta,
  rightPanelWidth,
  workspaceWidth,
}: {
  currentLeftPanelWidth: number;
  delta: number;
  rightPanelWidth: number;
  workspaceWidth: number;
}) {
  return clampNumber(
    currentLeftPanelWidth + delta,
    LEFT_PANEL_MIN,
    workspaceLeftPanelMax(workspaceWidth, rightPanelWidth),
  );
}

export function resizeRightPanelWidth({
  currentRightPanelWidth,
  delta,
  leftPanelCollapsed,
  leftPanelWidth,
  workspaceWidth,
}: {
  currentRightPanelWidth: number;
  delta: number;
  leftPanelCollapsed: boolean;
  leftPanelWidth: number;
  workspaceWidth: number;
}) {
  return clampNumber(
    currentRightPanelWidth + delta,
    RIGHT_PANEL_MIN,
    workspaceRightPanelMax(workspaceWidth, leftPanelWidth, leftPanelCollapsed),
  );
}

export function resizeWorkspacePanelFromPointer({
  currentX,
  leftPanelCollapsed,
  startLeftWidth,
  startRightWidth,
  startX,
  target,
  workspaceWidth,
}: {
  currentX: number;
  leftPanelCollapsed: boolean;
  startLeftWidth: number;
  startRightWidth: number;
  startX: number;
  target: WorkspaceResizeTarget;
  workspaceWidth: number;
}): WorkspacePanelWidths {
  const deltaX = currentX - startX;

  if (target === "left") {
    return {
      leftPanelWidth: resizeLeftPanelWidth({
        currentLeftPanelWidth: startLeftWidth,
        delta: deltaX,
        rightPanelWidth: startRightWidth,
        workspaceWidth,
      }),
      rightPanelWidth: startRightWidth,
    };
  }

  return {
    leftPanelWidth: startLeftWidth,
    rightPanelWidth: resizeRightPanelWidth({
      currentRightPanelWidth: startRightWidth,
      delta: -deltaX,
      leftPanelCollapsed,
      leftPanelWidth: startLeftWidth,
      workspaceWidth,
    }),
  };
}

export function workspaceLayoutCssVariables({
  leftPanelCollapsed,
  leftPanelWidth,
  rightPanelWidth,
}: WorkspaceLayoutSnapshot): WorkspaceLayoutCssVariables {
  const leftColumnWidth = leftPanelCollapsed
    ? LEFT_PANEL_COLLAPSED_WIDTH
    : leftPanelWidth;

  return {
    "--workspace-left-width": `${leftColumnWidth}px`,
    "--workspace-right-width": `${rightPanelWidth}px`,
  };
}

export function workspaceGridStyle(
  layout: WorkspaceLayoutSnapshot,
): WorkspaceLayoutStyle {
  return {
    ...workspaceLayoutCssVariables(layout),
    gridTemplateColumns: WORKSPACE_GRID_TEMPLATE_COLUMNS,
  };
}
