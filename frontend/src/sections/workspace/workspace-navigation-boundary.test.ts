import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import test from "node:test";

const ROUTE_SETTER_NAMES = [
  "setProjectIdParam",
  "setThreadId",
  "setDocumentIds",
  "clearProjectScopedRouteState",
  "setProjectScopedRouteState",
];

const ALLOWED_ROUTE_SETTER_OWNERS = new Set([
  "hooks/use-workspace-route-state.ts",
  "sections/workspace/workspace-navigation.tsx",
]);

const FORBIDDEN_CHAT_NAVIGATION_REGISTRARS = [
  "setResetChatDraftCommand",
  "WorkspaceChatBridgeProvider",
  "useWorkspaceChatBridge",
  "workspace-chat-bridge",
];
const FORBIDDEN_CHAT_RESET_RELAYS = [
  "pendingNewThreadSubmissionResetToken",
  "handledPendingNewThreadSubmissionResetTokenRef",
  "resetPendingNewThreadSubmission",
];
const COMMAND_CHANGE_REGISTRAR_PATTERN =
  /\bon[A-Z][A-Za-z0-9]*CommandsChange\b/g;
const CHAT_PANEL_SOURCE_PATH = join(
  process.cwd(),
  "src/sections/chat/chat-panel.tsx",
);
const PROJECT_ACTIONS_SOURCE_PATH = join(
  process.cwd(),
  "src/hooks/use-project-actions.ts",
);
const WORKSPACE_NAVIGATION_SOURCE_PATH = join(
  process.cwd(),
  "src/sections/workspace/workspace-navigation.tsx",
);
const WORKSPACE_NAVIGATION_COORDINATOR_SOURCE_PATH = join(
  process.cwd(),
  "src/sections/workspace/workspace-navigation-coordinator.ts",
);
const FORBIDDEN_PROJECT_ACTION_DOM_MARKERS = ["data-project-action-menu"];
const FORBIDDEN_NAVIGATION_BOUNDARY_MODE_FLAGS = ["provideNavigationBoundary"];
const FORBIDDEN_ADAPTER_DECISION_LEAKS = [
  "adapterCommitToken",
  "adapterDecision",
  "routeCommitToken",
];
const FORBIDDEN_HOOK_CURRENTNESS_COUNTERS = [
  "routeActionSequenceRef",
  "transactionIdRef",
];

function sourceFiles(root: string): string[] {
  return readdirSync(root).flatMap((entry) => {
    const path = join(root, entry);
    const stat = statSync(path);
    if (stat.isDirectory()) {
      return sourceFiles(path);
    }
    if (!/\.(ts|tsx)$/.test(entry)) {
      return [];
    }
    if (
      entry.includes(".test.") ||
      entry.endsWith("test-utils.ts") ||
      entry.endsWith("test-utils.tsx")
    ) {
      return [];
    }
    return [path];
  });
}

function routeSetterUsages(source: string): string[] {
  return ROUTE_SETTER_NAMES.filter((name) =>
    new RegExp(`\\b${name}\\b`).test(source),
  );
}

test("secondary leak detector keeps raw route setters owned by workspace navigation", () => {
  // Behavior-level route transaction tests in workspace-scope.test.tsx are the
  // primary boundary. This source fence is intentionally narrow: it only guards
  // public raw setter reachability outside the route-state hook and navigation
  // transaction module.
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const relativePath = relative(srcRoot, file).split(sep).join("/");
    if (ALLOWED_ROUTE_SETTER_OWNERS.has(relativePath)) {
      return [];
    }

    const source = readFileSync(file, "utf8");
    const setters = routeSetterUsages(source);
    if (setters.length === 0) {
      return [];
    }
    return [`${relativePath}: ${setters.join(", ")}`];
  });

  assert.deepEqual(violations, []);
});

test("workspace chat navigation boundary does not expose mutable registrars", () => {
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const source = readFileSync(file, "utf8");
    const forbiddenNames = FORBIDDEN_CHAT_NAVIGATION_REGISTRARS.filter((name) =>
      source.includes(name),
    );
    const commandChangeRegistrars =
      source.match(COMMAND_CHANGE_REGISTRAR_PATTERN) ?? [];
    if (forbiddenNames.length === 0 && commandChangeRegistrars.length === 0) {
      return [];
    }

    return [
      `${relative(srcRoot, file).split(sep).join("/")}: ${[
        ...forbiddenNames,
        ...commandChangeRegistrars,
      ].join(", ")}`,
    ];
  });

  assert.deepEqual(violations, []);
});

test("chat panel does not publish draft reset commands into navigation", () => {
  const source = readFileSync(CHAT_PANEL_SOURCE_PATH, "utf8");

  assert.deepEqual(source.match(COMMAND_CHANGE_REGISTRAR_PATTERN) ?? [], []);
  assert.equal(source.includes("useWorkspaceNavigationChatBoundary"), false);
});

test("New Chat is not relayed through numeric reset props or callback refs", () => {
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const source = readFileSync(file, "utf8");
    const forbiddenNames = FORBIDDEN_CHAT_RESET_RELAYS.filter((name) =>
      source.includes(name),
    );
    return forbiddenNames.length === 0
      ? []
      : [
          `${relative(srcRoot, file).split(sep).join("/")}: ${forbiddenNames.join(", ")}`,
        ];
  });

  assert.deepEqual(violations, []);
});

test("project actions do not own route api currentness", () => {
  const source = readFileSync(PROJECT_ACTIONS_SOURCE_PATH, "utf8");

  assert.equal(
    source.includes("prepareSelectProjectForCurrentWorkspace"),
    false,
  );
  assert.equal(source.includes("requestApiUrl === apiUrl"), false);
});

test("workspace navigation composition has no provider ownership mode flag", () => {
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const source = readFileSync(file, "utf8");
    const forbiddenNames = FORBIDDEN_NAVIGATION_BOUNDARY_MODE_FLAGS.filter(
      (name) => source.includes(name),
    );
    if (forbiddenNames.length === 0) {
      return [];
    }

    return [
      `${relative(srcRoot, file).split(sep).join("/")}: ${forbiddenNames.join(
        ", ",
      )}`,
    ];
  });

  assert.deepEqual(violations, []);
});

test("workspace navigation exposes commands and presentation through separate contexts", () => {
  const source = readFileSync(WORKSPACE_NAVIGATION_SOURCE_PATH, "utf8");

  assert.equal(source.includes("WorkspaceNavigationCommandContext"), true);
  assert.equal(source.includes("WorkspaceNavigationPresentationContext"), true);
  assert.equal(source.includes("transactionIdRef"), false);
  assert.equal(source.includes("routeActionSequenceRef"), false);
  assert.equal(source.includes("prepareProjectSelectionIntent"), false);
  assert.equal(
    source.includes("prepareProjectDeleteFallbackForCurrentWorkspace"),
    false,
  );
  for (const name of FORBIDDEN_ADAPTER_DECISION_LEAKS) {
    assert.equal(source.includes(name), false);
  }
  for (const name of FORBIDDEN_HOOK_CURRENTNESS_COUNTERS) {
    assert.equal(source.includes(name), false);
  }
});

test("workspace navigation keeps route identity out of presentation and preference ownership out of the coordinator", () => {
  const source = readFileSync(
    WORKSPACE_NAVIGATION_COORDINATOR_SOURCE_PATH,
    "utf8",
  );

  for (const removedConcept of [
    "bufferedActiveProjectConvergence",
    "lastActiveProjectPreference",
    "pendingPreferenceOwners",
    "selectionCaptures",
    "deleteCaptures",
    "convergeActiveProjectPreference",
  ]) {
    assert.equal(source.includes(removedConcept), false);
  }
  const presentationStart = source.indexOf(
    "export type NavigationPresentation",
  );
  const presentationEnd = source.indexOf(
    "export const INITIAL_NAVIGATION_PRESENTATION",
  );
  assert.notEqual(presentationStart, -1);
  assert.notEqual(presentationEnd, -1);
  assert.equal(
    source.slice(presentationStart, presentationEnd).includes("projectId"),
    false,
  );
});

test("rename form and project action menu do not share DOM marker policy", () => {
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const source = readFileSync(file, "utf8");
    const forbiddenNames = FORBIDDEN_PROJECT_ACTION_DOM_MARKERS.filter((name) =>
      source.includes(name),
    );
    if (forbiddenNames.length === 0) {
      return [];
    }

    return [
      `${relative(srcRoot, file).split(sep).join("/")}: ${forbiddenNames.join(
        ", ",
      )}`,
    ];
  });

  assert.deepEqual(violations, []);
});
