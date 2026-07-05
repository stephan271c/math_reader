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
