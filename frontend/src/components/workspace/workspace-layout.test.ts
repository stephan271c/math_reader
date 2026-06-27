import assert from "node:assert/strict";
import test from "node:test";

import {
  clampWorkspacePanelWidths,
  readWorkspaceLayoutStorage,
  resizeLeftPanelWidth,
  resizeRightPanelWidth,
  resizeWorkspacePanelFromPointer,
  WORKSPACE_GRID_TEMPLATE_COLUMNS,
  WORKSPACE_LAYOUT_STORAGE_KEYS,
  WORKSPACE_RESIZE_STEP,
  workspaceGridStyle,
  workspaceLayoutCssVariables,
  writeWorkspaceLayoutStorage,
} from "./workspace-layout-model";

function memoryStorage(initial: Record<string, string> = {}) {
  const values = new Map(Object.entries(initial));

  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => {
      values.set(key, value);
    },
    values,
  };
}

test("workspace layout storage reads clamped panel widths and collapse state", () => {
  const storage = memoryStorage({
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftCollapsed]: "true",
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftWidth]: "999",
    [WORKSPACE_LAYOUT_STORAGE_KEYS.rightWidth]: "120",
  });

  assert.deepEqual(readWorkspaceLayoutStorage(storage), {
    leftPanelCollapsed: true,
    leftPanelWidth: 460,
    rightPanelWidth: 320,
  });
});

test("workspace layout storage falls back for missing and invalid values", () => {
  const storage = memoryStorage({
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftCollapsed]: "sometimes",
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftWidth]: "not-a-number",
  });

  assert.deepEqual(readWorkspaceLayoutStorage(storage), {
    leftPanelCollapsed: false,
    leftPanelWidth: 320,
    rightPanelWidth: 420,
  });
});

test("workspace layout storage writes panel widths and collapse state", () => {
  const storage = memoryStorage();

  writeWorkspaceLayoutStorage(storage, {
    leftPanelCollapsed: true,
    leftPanelWidth: 336,
    rightPanelWidth: 404,
  });

  assert.deepEqual(Object.fromEntries(storage.values), {
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftCollapsed]: "true",
    [WORKSPACE_LAYOUT_STORAGE_KEYS.leftWidth]: "336",
    [WORKSPACE_LAYOUT_STORAGE_KEYS.rightWidth]: "404",
  });
});

test("workspace panel clamp preserves the center minimum width", () => {
  assert.deepEqual(
    clampWorkspacePanelWidths({
      leftPanelCollapsed: false,
      leftPanelWidth: 460,
      rightPanelWidth: 620,
      workspaceWidth: 1100,
    }),
    {
      leftPanelWidth: 300,
      rightPanelWidth: 320,
    },
  );
});

test("workspace panel clamp uses collapsed left width for right panel limits", () => {
  assert.deepEqual(
    clampWorkspacePanelWidths({
      leftPanelCollapsed: true,
      leftPanelWidth: 460,
      rightPanelWidth: 620,
      workspaceWidth: 1000,
    }),
    {
      leftPanelWidth: 260,
      rightPanelWidth: 472,
    },
  );
});

test("workspace resize helpers apply keyboard step deltas with clamps", () => {
  assert.equal(
    resizeLeftPanelWidth({
      currentLeftPanelWidth: 320,
      delta: WORKSPACE_RESIZE_STEP,
      rightPanelWidth: 420,
      workspaceWidth: 1400,
    }),
    336,
  );
  assert.equal(
    resizeRightPanelWidth({
      currentRightPanelWidth: 420,
      delta: -WORKSPACE_RESIZE_STEP,
      leftPanelCollapsed: false,
      leftPanelWidth: 320,
      workspaceWidth: 1400,
    }),
    404,
  );
});

test("workspace pointer resize adjusts the targeted panel only", () => {
  assert.deepEqual(
    resizeWorkspacePanelFromPointer({
      currentX: 580,
      leftPanelCollapsed: false,
      startLeftWidth: 320,
      startRightWidth: 420,
      startX: 500,
      target: "left",
      workspaceWidth: 1400,
    }),
    {
      leftPanelWidth: 400,
      rightPanelWidth: 420,
    },
  );

  assert.deepEqual(
    resizeWorkspacePanelFromPointer({
      currentX: 420,
      leftPanelCollapsed: false,
      startLeftWidth: 320,
      startRightWidth: 420,
      startX: 500,
      target: "right",
      workspaceWidth: 1400,
    }),
    {
      leftPanelWidth: 320,
      rightPanelWidth: 500,
    },
  );
});

test("workspace layout css variables reflect left panel collapse state", () => {
  assert.deepEqual(
    workspaceLayoutCssVariables({
      leftPanelCollapsed: false,
      leftPanelWidth: 320,
      rightPanelWidth: 420,
    }),
    {
      "--workspace-left-width": "320px",
      "--workspace-right-width": "420px",
    },
  );
  assert.deepEqual(
    workspaceLayoutCssVariables({
      leftPanelCollapsed: true,
      leftPanelWidth: 320,
      rightPanelWidth: 420,
    }),
    {
      "--workspace-left-width": "48px",
      "--workspace-right-width": "420px",
    },
  );
});

test("workspace grid style uses stable css variable columns", () => {
  assert.deepEqual(
    workspaceGridStyle({
      leftPanelCollapsed: false,
      leftPanelWidth: 336,
      rightPanelWidth: 404,
    }),
    {
      "--workspace-left-width": "336px",
      "--workspace-right-width": "404px",
      gridTemplateColumns: WORKSPACE_GRID_TEMPLATE_COLUMNS,
    },
  );
});
