import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import {
  ChatRunRegistryProvider,
  useChatRunRegistry,
  type ChatRunRegistry,
} from "@/sections/chat/run/active-chat-run";
import type {
  ChatRunHandle,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";

const scope: ThreadChatRunScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

function renderRegistry(onRender?: (registry: ChatRunRegistry) => void) {
  let registry: ChatRunRegistry | null = null;

  function Consumer() {
    registry = useChatRunRegistry();
    onRender?.(registry);
    return null;
  }

  const view = render(
    createElement(ChatRunRegistryProvider, null, createElement(Consumer)),
  );

  return {
    get registry() {
      assert.ok(registry, "registry was not captured");
      return registry;
    },
    view,
  };
}

function requireHandle(handle: ChatRunHandle | null): ChatRunHandle {
  assert.ok(handle);
  return handle;
}

test("atomic start rejects a same-thread run without replacing it", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());

  let firstHandle!: ChatRunHandle;
  let secondHandle: ChatRunHandle | null = null;
  act(() => {
    firstHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    secondHandle = harness.registry.tryStartThreadRun({
      ...scope,
      apiUrl: "http://other-api.test",
      projectId: "project-2",
    });
  });

  assert.equal(secondHandle, null);
  assert.equal(firstHandle.signal.aborted, false);
  assert.equal(firstHandle.canApplyResult(), true);
  assert.equal(harness.registry.isThreadRunActive(scope.threadId), true);
});

test("different threads can run concurrently", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const otherScope = { ...scope, threadId: "thread-2" };

  let firstHandle!: ChatRunHandle;
  let secondHandle!: ChatRunHandle;
  act(() => {
    firstHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    secondHandle = requireHandle(
      harness.registry.tryStartThreadRun(otherScope),
    );
  });

  assert.equal(firstHandle.canApplyResult(), true);
  assert.equal(secondHandle.canApplyResult(), true);
  assert.equal(harness.registry.isThreadRunActive(scope.threadId), true);
  assert.equal(harness.registry.isThreadRunActive(otherScope.threadId), true);
});

test("settlement removes only the exact current handle", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());

  let firstHandle!: ChatRunHandle;
  let secondHandle!: ChatRunHandle;
  act(() => {
    firstHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    assert.equal(harness.registry.settleThreadRun(firstHandle), true);
    secondHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    assert.equal(harness.registry.settleThreadRun(firstHandle), false);
  });

  assert.equal(firstHandle.canApplyResult(), false);
  assert.equal(secondHandle.canApplyResult(), true);
  assert.equal(harness.registry.isThreadRunActive(scope.threadId), true);
});

test("stop removes before abort and restores at most once", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  let userStops = 0;
  let activeDuringAbort: boolean | null = null;
  let nestedStopResult: boolean | null = null;

  let handle!: ChatRunHandle;
  act(() => {
    handle = requireHandle(
      harness.registry.tryStartThreadRun(scope, {
        onUserStop: () => {
          userStops += 1;
          nestedStopResult = harness.registry.stopThreadRun(scope.threadId);
        },
      }),
    );
    handle.signal.addEventListener("abort", () => {
      activeDuringAbort = harness.registry.isThreadRunActive(scope.threadId);
    });
    assert.equal(harness.registry.stopThreadRun(scope.threadId), true);
    assert.equal(harness.registry.stopThreadRun(scope.threadId), false);
  });

  assert.equal(handle.signal.aborted, true);
  assert.equal(handle.canApplyResult(), false);
  assert.equal(activeDuringAbort, false);
  assert.equal(nestedStopResult, false);
  assert.equal(userStops, 1);
});

test("thread retirement matches deletion scope and leaves other threads active", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const backgroundScope = { ...scope, threadId: "thread-2" };

  let retiredHandle!: ChatRunHandle;
  let backgroundHandle!: ChatRunHandle;
  act(() => {
    retiredHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    backgroundHandle = requireHandle(
      harness.registry.tryStartThreadRun(backgroundScope),
    );
    harness.registry.retireRunsForThread({
      ...scope,
      projectId: "different-project",
    });
  });
  assert.equal(retiredHandle.canApplyResult(), true);

  act(() => {
    harness.registry.retireRunsForThread(scope);
  });

  assert.equal(retiredHandle.signal.aborted, true);
  assert.equal(retiredHandle.canApplyResult(), false);
  assert.equal(backgroundHandle.signal.aborted, false);
  assert.equal(backgroundHandle.canApplyResult(), true);
});

test("project retirement aborts all and only matching active transports", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const secondProjectThread = { ...scope, threadId: "thread-2" };
  const otherProjectScope = {
    ...scope,
    projectId: "project-2",
    threadId: "thread-3",
  };

  let firstHandle!: ChatRunHandle;
  let secondHandle!: ChatRunHandle;
  let otherHandle!: ChatRunHandle;
  act(() => {
    firstHandle = requireHandle(harness.registry.tryStartThreadRun(scope));
    secondHandle = requireHandle(
      harness.registry.tryStartThreadRun(secondProjectThread),
    );
    otherHandle = requireHandle(
      harness.registry.tryStartThreadRun(otherProjectScope),
    );
    harness.registry.retireRunsForProject({
      apiUrl: scope.apiUrl,
      projectId: scope.projectId,
    });
  });

  assert.equal(firstHandle.signal.aborted, true);
  assert.equal(secondHandle.signal.aborted, true);
  assert.equal(otherHandle.signal.aborted, false);
  assert.equal(otherHandle.canApplyResult(), true);
});

test("API retirement publishes removals before abort without user-stop effects", (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const otherApiScope = {
    ...scope,
    apiUrl: "http://other-api.test",
    threadId: "thread-2",
  };
  const secondOldApiScope = { ...scope, threadId: "thread-3" };
  let userStops = 0;
  let activeDuringAbort: boolean | null = null;

  let retiredHandle!: ChatRunHandle;
  let secondRetiredHandle!: ChatRunHandle;
  let otherHandle!: ChatRunHandle;
  act(() => {
    retiredHandle = requireHandle(
      harness.registry.tryStartThreadRun(scope, {
        onUserStop: () => {
          userStops += 1;
        },
      }),
    );
    otherHandle = requireHandle(
      harness.registry.tryStartThreadRun(otherApiScope),
    );
    secondRetiredHandle = requireHandle(
      harness.registry.tryStartThreadRun(secondOldApiScope),
    );
    retiredHandle.signal.addEventListener("abort", () => {
      activeDuringAbort = harness.registry.isThreadRunActive(scope.threadId);
    });
    harness.registry.retireRunsForApi(scope.apiUrl);
  });

  assert.equal(activeDuringAbort, false);
  assert.equal(retiredHandle.signal.aborted, true);
  assert.equal(retiredHandle.canApplyResult(), false);
  assert.equal(secondRetiredHandle.signal.aborted, true);
  assert.equal(secondRetiredHandle.canApplyResult(), false);
  assert.equal(userStops, 0);
  assert.equal(otherHandle.signal.aborted, false);
  assert.equal(otherHandle.canApplyResult(), true);
});

test("React consumers observe inactive, active, and inactive publications", async (t) => {
  const observed: boolean[] = [];
  const harness = renderRegistry((registry) => {
    observed.push(registry.isThreadRunActive(scope.threadId));
  });
  t.after(() => harness.view.unmount());

  let handle!: ChatRunHandle;
  act(() => {
    handle = requireHandle(harness.registry.tryStartThreadRun(scope));
  });
  act(() => {
    harness.registry.settleThreadRun(handle);
  });

  await waitFor(() => {
    assert.deepEqual(observed, [false, true, false]);
  });
});
