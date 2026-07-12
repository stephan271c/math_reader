import assert from "node:assert/strict";
import test from "node:test";

import type {
  ProjectScopedRouteStateUpdater,
  WorkspaceRouteValues,
} from "@/hooks/use-workspace-route-state";
import { createWorkspaceNavigationRouteAdapter } from "./workspace-navigation-route-adapter";

const route: WorkspaceRouteValues = {
  apiUrl: "http://api.test",
  assistantId: "assistant",
  documentIds: [],
  projectId: "project-1",
  threadId: null,
};

test("route adapter reports only its guarded updater decision", async () => {
  let applyUpdate: ProjectScopedRouteStateUpdater = () => {
    throw new Error("Route updater was not captured");
  };
  let resolveSetter!: (
    value: URLSearchParams | PromiseLike<URLSearchParams>,
  ) => void;
  const setterPromise = new Promise<URLSearchParams>((resolve) => {
    resolveSetter = resolve;
  });
  const adapter = createWorkspaceNavigationRouteAdapter(async (update) => {
    assert.equal(typeof update, "function");
    applyUpdate = update as ProjectScopedRouteStateUpdater;
    return setterPromise;
  });
  let current = true;

  const outcomePromise = adapter.commit({
    isCurrent: () => current,
    update: () => ({ projectId: "project-2", threadId: "thread-2" }),
  });
  current = false;
  assert.deepEqual(applyUpdate(route), {});

  resolveSetter(
    new URLSearchParams({ projectId: "project-2", threadId: "thread-2" }),
  );

  assert.equal(await outcomePromise, "stale");
});

test("route adapter keeps project and thread in one functional update", async () => {
  let updateResult: ReturnType<ProjectScopedRouteStateUpdater> | null = null;
  const adapter = createWorkspaceNavigationRouteAdapter(async (update) => {
    assert.equal(typeof update, "function");
    updateResult = (update as ProjectScopedRouteStateUpdater)(route);
    return new URLSearchParams();
  });

  const outcome = await adapter.commit({
    isCurrent: () => true,
    update: () => ({ projectId: "project-2", threadId: "thread-2" }),
  });

  assert.equal(outcome, "committed");
  assert.deepEqual(updateResult, {
    projectId: "project-2",
    threadId: "thread-2",
  });
});

test("batched matching URL values do not replace each updater's local decision", async () => {
  const updaters: ProjectScopedRouteStateUpdater[] = [];
  const setters = [
    createDeferred<URLSearchParams>(),
    createDeferred<URLSearchParams>(),
  ];
  const adapter = createWorkspaceNavigationRouteAdapter(async (update) => {
    const index = updaters.length;
    updaters.push(update as ProjectScopedRouteStateUpdater);
    return setters[index]!.promise;
  });
  let oldCurrent = true;

  const oldCommit = adapter.commit({
    isCurrent: () => oldCurrent,
    update: () => ({ projectId: "project-2", threadId: null }),
  });
  oldCurrent = false;
  const newCommit = adapter.commit({
    isCurrent: () => true,
    update: () => ({ projectId: "project-2", threadId: null }),
  });

  assert.deepEqual(updaters[1]!(route), {
    projectId: "project-2",
    threadId: null,
  });
  setters[1]!.resolve(new URLSearchParams({ projectId: "project-2" }));
  assert.equal(await newCommit, "committed");

  assert.deepEqual(updaters[0]!(route), {});
  setters[0]!.resolve(new URLSearchParams({ projectId: "project-2" }));
  assert.equal(await oldCommit, "stale");
});

function createDeferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}
