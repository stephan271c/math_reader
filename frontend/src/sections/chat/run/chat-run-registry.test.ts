import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { act, render } from "@testing-library/react";

import {
  ChatRunRegistryProvider,
  useChatRunRegistryCommands,
  useIsThreadRunActive,
  type ChatRunRegistryCommands,
} from "@/sections/chat/run/active-chat-run";
import {
  createChatRunRegistryStore,
  EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT,
  type ChatRunRegistryStore,
} from "@/sections/chat/run/chat-run-registry-store";
import type {
  ChatRunHandle,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";

const scope: ThreadChatRunScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

function requireHandle(handle: ChatRunHandle | null): ChatRunHandle {
  assert.ok(handle);
  return handle;
}

function isActive(store: ChatRunRegistryStore, threadId: string): boolean {
  return store.getSnapshot().activeThreadIds.includes(threadId);
}

test("atomic start rejects a same-thread run without replacing it", () => {
  const store = createChatRunRegistryStore();
  const firstSnapshot = store.getSnapshot();
  const firstHandle = requireHandle(store.tryStartThreadRun(scope));
  const activeSnapshot = store.getSnapshot();
  const secondHandle = store.tryStartThreadRun({
    ...scope,
    apiUrl: "http://other-api.test",
    projectId: "project-2",
  });

  assert.equal(secondHandle, null);
  assert.equal(store.getSnapshot(), activeSnapshot);
  assert.notEqual(activeSnapshot, firstSnapshot);
  assert.equal(firstHandle.signal.aborted, false);
  assert.equal(firstHandle.canApplyResult(), true);
  assert.equal(isActive(store, scope.threadId), true);
});

test("different threads can run concurrently", () => {
  const store = createChatRunRegistryStore();
  const otherScope = { ...scope, threadId: "thread-2" };
  const firstHandle = requireHandle(store.tryStartThreadRun(scope));
  const secondHandle = requireHandle(store.tryStartThreadRun(otherScope));

  assert.equal(firstHandle.canApplyResult(), true);
  assert.equal(secondHandle.canApplyResult(), true);
  assert.deepEqual(
    [...store.getSnapshot().activeThreadIds],
    [scope.threadId, otherScope.threadId],
  );
});

test("settlement removes only the exact current handle", () => {
  const store = createChatRunRegistryStore();
  const firstHandle = requireHandle(store.tryStartThreadRun(scope));

  assert.equal(store.settleThreadRun(firstHandle), true);
  const secondHandle = requireHandle(store.tryStartThreadRun(scope));
  const replacementSnapshot = store.getSnapshot();

  assert.equal(store.settleThreadRun(firstHandle), false);
  assert.equal(store.getSnapshot(), replacementSnapshot);
  assert.equal(firstHandle.canApplyResult(), false);
  assert.equal(secondHandle.canApplyResult(), true);
  assert.equal(isActive(store, scope.threadId), true);
});

test("stop publishes removal before abort and restores at most once", () => {
  const store = createChatRunRegistryStore();
  let userStops = 0;
  let activeDuringPublication: boolean | null = null;
  let activeDuringAbort: boolean | null = null;
  let nestedStopResult: boolean | null = null;
  const unsubscribe = store.subscribe(() => {
    activeDuringPublication = isActive(store, scope.threadId);
  });
  const handle = requireHandle(
    store.tryStartThreadRun(scope, {
      onUserStop: () => {
        userStops += 1;
        nestedStopResult = store.stopThreadRun(scope.threadId);
      },
    }),
  );
  handle.signal.addEventListener("abort", () => {
    activeDuringAbort = isActive(store, scope.threadId);
  });

  assert.equal(store.stopThreadRun(scope.threadId), true);
  assert.equal(store.stopThreadRun(scope.threadId), false);

  assert.equal(handle.signal.aborted, true);
  assert.equal(handle.canApplyResult(), false);
  assert.equal(activeDuringPublication, false);
  assert.equal(activeDuringAbort, false);
  assert.equal(nestedStopResult, false);
  assert.equal(userStops, 1);
  unsubscribe();
});

test("thread, project, and API retirement select matching runs only", () => {
  const store = createChatRunRegistryStore();
  const projectSiblingScope = { ...scope, threadId: "thread-2" };
  const otherProjectScope = {
    ...scope,
    projectId: "project-2",
    threadId: "thread-3",
  };
  const otherApiScope = {
    ...scope,
    apiUrl: "http://other-api.test",
    threadId: "thread-4",
  };
  const threadHandle = requireHandle(store.tryStartThreadRun(scope));
  const projectSiblingHandle = requireHandle(
    store.tryStartThreadRun(projectSiblingScope),
  );
  const otherProjectHandle = requireHandle(
    store.tryStartThreadRun(otherProjectScope),
  );
  const otherApiHandle = requireHandle(store.tryStartThreadRun(otherApiScope));

  store.retireRunsForThread({ ...scope, projectId: "wrong-project" });
  assert.equal(threadHandle.canApplyResult(), true);
  store.retireRunsForThread(scope);
  assert.equal(threadHandle.signal.aborted, true);

  store.retireRunsForProject({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
  });
  assert.equal(projectSiblingHandle.signal.aborted, true);
  assert.equal(otherProjectHandle.signal.aborted, false);

  store.retireRunsForApi(scope.apiUrl);
  assert.equal(otherProjectHandle.signal.aborted, true);
  assert.equal(otherApiHandle.signal.aborted, false);
  assert.equal(otherApiHandle.canApplyResult(), true);
});

test("retirement publishes once before abort without user-stop effects", () => {
  const store = createChatRunRegistryStore();
  const secondScope = { ...scope, threadId: "thread-2" };
  let notifications = 0;
  let userStops = 0;
  const firstHandle = requireHandle(
    store.tryStartThreadRun(scope, {
      onUserStop: () => {
        userStops += 1;
      },
    }),
  );
  const secondHandle = requireHandle(store.tryStartThreadRun(secondScope));
  const activeDuringAbort: boolean[] = [];
  firstHandle.signal.addEventListener("abort", () => {
    activeDuringAbort.push(isActive(store, scope.threadId));
  });
  secondHandle.signal.addEventListener("abort", () => {
    activeDuringAbort.push(isActive(store, secondScope.threadId));
  });
  store.subscribe(() => {
    notifications += 1;
  });

  store.retireRunsForApi(scope.apiUrl);

  assert.equal(notifications, 1);
  assert.deepEqual(activeDuringAbort, [false, false]);
  assert.equal(userStops, 0);
});

test("real mutations notify once while no-op commands do not publish", () => {
  const store = createChatRunRegistryStore();
  let notifications = 0;
  store.subscribe(() => {
    notifications += 1;
  });
  const emptySnapshot = store.getSnapshot();

  assert.equal(store.stopThreadRun(scope.threadId), false);
  store.retireRunsForApi(scope.apiUrl);
  store.retireRunsForProject({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
  });
  store.retireRunsForThread(scope);
  assert.equal(store.getSnapshot(), emptySnapshot);
  assert.equal(notifications, 0);

  const handle = requireHandle(store.tryStartThreadRun(scope));
  assert.equal(notifications, 1);
  assert.equal(store.settleThreadRun(handle), true);
  assert.equal(notifications, 2);
  assert.equal(store.settleThreadRun(handle), false);
  assert.equal(notifications, 2);
});

test("dispose is terminal under reentrant notification and abort callbacks", () => {
  const store = createChatRunRegistryStore();
  const secondScope = { ...scope, threadId: "thread-2" };
  const reentrantScope = { ...scope, threadId: "thread-reentrant" };
  let notifications = 0;
  let userStops = 0;
  let notificationAdmission: ChatRunHandle | null | undefined;
  let abortAdmission: ChatRunHandle | null | undefined;
  let retainedListenerCalls = 0;
  store.subscribe(() => {
    notifications += 1;
    if (store.getSnapshot().activeThreadIds.length === 0) {
      notificationAdmission = store.tryStartThreadRun(reentrantScope);
      store.subscribe(() => {
        retainedListenerCalls += 1;
      });
    }
  });
  const firstHandle = requireHandle(
    store.tryStartThreadRun(scope, {
      onUserStop: () => {
        userStops += 1;
      },
    }),
  );
  const secondHandle = requireHandle(store.tryStartThreadRun(secondScope));
  firstHandle.signal.addEventListener("abort", () => {
    abortAdmission = store.tryStartThreadRun(reentrantScope);
  });

  store.dispose();
  store.dispose();

  assert.equal(notificationAdmission, null);
  assert.equal(abortAdmission, null);
  assert.equal(notifications, 3);
  assert.equal(retainedListenerCalls, 0);
  assert.equal(store.getSnapshot(), EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT);
  assert.equal(firstHandle.signal.aborted, true);
  assert.equal(secondHandle.signal.aborted, true);
  assert.equal(firstHandle.canApplyResult(), false);
  assert.equal(secondHandle.canApplyResult(), false);
  assert.equal(userStops, 0);
  assert.equal(store.tryStartThreadRun(scope), null);
  assert.equal(store.stopThreadRun(scope.threadId), false);
  assert.equal(store.settleThreadRun(firstHandle), false);
  store.retireRunsForThread(scope);
  store.retireRunsForProject({
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
  });
  store.retireRunsForApi(scope.apiUrl);
  store.subscribe(() => {
    retainedListenerCalls += 1;
  });
  assert.equal(retainedListenerCalls, 0);
});

test("the server snapshot is one stable empty snapshot without runtime handles", () => {
  const firstStore = createChatRunRegistryStore();
  const secondStore = createChatRunRegistryStore();
  const serverObserved: boolean[] = [];

  function ServerProbe() {
    serverObserved.push(useIsThreadRunActive(scope.threadId));
    return null;
  }

  assert.equal(firstStore.getSnapshot(), EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT);
  assert.equal(secondStore.getSnapshot(), EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT);
  assert.deepEqual(Object.keys(EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT), [
    "activeThreadIds",
  ]);
  assert.equal(EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT.activeThreadIds.length, 0);

  renderToString(
    createElement(ChatRunRegistryProvider, null, createElement(ServerProbe)),
  );
  assert.deepEqual(serverObserved, [false]);

  const handle = requireHandle(firstStore.tryStartThreadRun(scope));
  firstStore.settleThreadRun(handle);
  assert.equal(firstStore.getSnapshot(), EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT);
});

test("React selector observes activity without command-context rerenders", async () => {
  const commands: { current?: ChatRunRegistryCommands } = {};
  let commandRenders = 0;
  const observed: boolean[] = [];

  function CommandProbe() {
    commands.current = useChatRunRegistryCommands();
    commandRenders += 1;
    return null;
  }

  function ActivityProbe() {
    observed.push(useIsThreadRunActive(scope.threadId));
    return null;
  }

  const view = render(
    createElement(
      ChatRunRegistryProvider,
      null,
      createElement(CommandProbe),
      createElement(ActivityProbe),
    ),
  );
  assert.ok(commands.current);
  const capturedCommands = commands.current;
  const unrelatedScope = { ...scope, threadId: "thread-2" };
  let unrelatedHandle!: ChatRunHandle;
  let targetHandle!: ChatRunHandle;

  act(() => {
    unrelatedHandle = requireHandle(
      capturedCommands.tryStartThreadRun(unrelatedScope),
    );
  });
  assert.equal(commandRenders, 1);

  act(() => {
    targetHandle = requireHandle(capturedCommands.tryStartThreadRun(scope));
  });
  assert.equal(observed.at(-1), true);
  assert.equal(commandRenders, 1);

  act(() => {
    capturedCommands.settleThreadRun(targetHandle);
  });
  assert.equal(observed.at(-1), false);
  assert.equal(commandRenders, 1);
  assert.deepEqual(
    observed.filter(
      (value, index) => index === 0 || observed[index - 1] !== value,
    ),
    [false, true, false],
  );

  view.unmount();
  await act(() => Promise.resolve());
  assert.equal(unrelatedHandle.signal.aborted, true);
  assert.equal(unrelatedHandle.canApplyResult(), false);
});

test("Strict Mode preserves commands through rehearsal and disposes on unmount", async () => {
  const commands: { current?: ChatRunRegistryCommands } = {};

  function CommandProbe() {
    commands.current = useChatRunRegistryCommands();
    return null;
  }

  const view = render(
    createElement(
      StrictMode,
      null,
      createElement(
        ChatRunRegistryProvider,
        null,
        createElement(CommandProbe),
      ),
    ),
  );
  assert.ok(commands.current);
  const capturedCommands = commands.current;
  let handle!: ChatRunHandle;

  act(() => {
    handle = requireHandle(capturedCommands.tryStartThreadRun(scope));
  });
  assert.equal(handle.canApplyResult(), true);
  assert.equal(handle.signal.aborted, false);

  view.unmount();
  await act(() => Promise.resolve());

  assert.equal(handle.signal.aborted, true);
  assert.equal(handle.canApplyResult(), false);
  assert.equal(capturedCommands.tryStartThreadRun(scope), null);
});
