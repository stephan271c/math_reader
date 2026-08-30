import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { render, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { useEffect } from "react";

import {
  useWorkspaceRouteState,
  WorkspaceRouteStateProvider,
  type WorkspaceRouteState,
} from "./use-workspace-route-state";

function RouteProbe({
  onRoute,
}: {
  onRoute: (route: WorkspaceRouteState) => void;
}) {
  const route = useWorkspaceRouteState();

  useEffect(() => {
    onRoute(route);
  }, [onRoute, route]);

  return null;
}

test("workspace routes remove backend-origin input during canonicalization", async () => {
  const searchParams = new URLSearchParams({
    apiUrl: "https://untrusted-api.test/ignored",
    assistantId: "assistant-1",
    documentIds: "doc-1,doc-2",
    projectId: "project-1",
    retained: "value",
    threadId: "thread-1",
  });
  const updates: UrlUpdateEvent[] = [];
  const routes: WorkspaceRouteState[] = [];

  render(
    <NuqsTestingAdapter
      hasMemory
      onUrlUpdate={(event) => updates.push(event)}
      resetUrlUpdateQueueOnMount={false}
      searchParams={searchParams}
    >
      <SearchParamsContext.Provider value={searchParams}>
        <WorkspaceRouteStateProvider>
          <RouteProbe onRoute={(nextRoute) => routes.push(nextRoute)} />
        </WorkspaceRouteStateProvider>
      </SearchParamsContext.Provider>
    </NuqsTestingAdapter>,
  );

  await waitFor(() => assert.equal(updates.length, 1));

  const canonicalUpdate = updates[0];
  assert.ok(canonicalUpdate);
  assert.equal(canonicalUpdate.options.history, "replace");
  assert.equal(canonicalUpdate.searchParams.has("apiUrl"), false);
  assert.equal(canonicalUpdate.searchParams.get("retained"), "value");
  assert.equal(canonicalUpdate.searchParams.get("projectId"), "project-1");
  assert.equal(canonicalUpdate.searchParams.get("threadId"), "thread-1");
  assert.equal(canonicalUpdate.searchParams.get("documentIds"), "doc-1,doc-2");

  const capturedRoute = routes.at(-1);
  assert.ok(capturedRoute);
  assert.equal("apiUrl" in capturedRoute, false);
  assert.equal(capturedRoute.projectId, "project-1");
  assert.equal(capturedRoute.threadId, "thread-1");
  assert.deepEqual(capturedRoute.documentIds, ["doc-1", "doc-2"]);
});
