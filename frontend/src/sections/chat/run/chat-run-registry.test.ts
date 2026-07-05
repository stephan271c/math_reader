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
  ChatRunAdmission,
  ChatRunRetirement,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";

const scope: ThreadChatRunScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

function renderRegistry() {
  let registry: ChatRunRegistry | null = null;

  function Consumer() {
    registry = useChatRunRegistry();
    return null;
  }

  const view = render(
    createElement(
      ChatRunRegistryProvider,
      null,
      createElement(Consumer),
    ),
  );

  return {
    get registry() {
      assert.ok(registry, "registry was not captured");
      return registry;
    },
    view,
  };
}

test("stale admissions cannot finish or fail a newer run", async (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const releaseReasons: string[] = [];

  let firstAdmission!: ChatRunAdmission;
  act(() => {
    firstAdmission = harness.registry.admitThreadRun(scope, {
      onRelease: (reason) => releaseReasons.push(`first:${reason}`),
    });
  });
  const firstOwnership =
    harness.registry.createRunStreamOwnership(firstAdmission);

  let secondAdmission!: ChatRunAdmission;
  act(() => {
    secondAdmission = harness.registry.admitThreadRun(scope, {
      onRelease: (reason) => releaseReasons.push(`second:${reason}`),
    });
  });

  assert.deepEqual(releaseReasons, ["first:supersede"]);
  assert.equal(firstOwnership.signal.aborted, true);
  assert.equal(firstOwnership.canApplyResult(), false);

  act(() => {
    assert.equal(harness.registry.finishRun(firstAdmission), false);
    assert.equal(
      harness.registry.failRun(firstAdmission, new Error("stale failure")),
      false,
    );
  });

  await waitFor(() => {
    const visibleRun = harness.registry.visibleRunForScope(scope);
    assert.ok(visibleRun);
    assert.equal(visibleRun.runId, secondAdmission.runId);
    assert.equal(visibleRun.error, null);
    assert.equal(visibleRun.lifecycle, "streaming");
  });
});

test("finish retains result authorization until thread retirement", async (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  const releaseReasons: string[] = [];

  let admission!: ChatRunAdmission;
  act(() => {
    admission = harness.registry.admitThreadRun(scope, {
      humanMessageId: "human-1",
      onRelease: (reason) => releaseReasons.push(reason),
    });
  });
  const resultOwnership =
    harness.registry.createRunResultOwnership(admission);

  assert.equal(Object.isFrozen(admission), true);
  assert.equal(Object.isFrozen(admission.scope), true);
  act(() => {
    assert.equal(harness.registry.finishRun(admission), true);
  });
  assert.deepEqual(releaseReasons, ["finish"]);
  assert.equal(resultOwnership.canApplyResult(), true);

  let retirements: ChatRunRetirement[] = [];
  act(() => {
    retirements = harness.registry.retireRunsForThread(scope);
  });
  assert.equal(retirements.length, 1);
  assert.equal(retirements[0]?.runId, admission.runId);
  assert.equal(retirements[0]?.lifecycle, "retired");
  assert.equal(resultOwnership.canApplyResult(), false);
});

test("post-finish result ownership remains authorized until thread retirement", async (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());

  let admission!: ChatRunAdmission;
  act(() => {
    admission = harness.registry.admitThreadRun(scope);
  });
  act(() => {
    assert.equal(harness.registry.finishRun(admission), true);
  });

  const resultOwnership =
    harness.registry.createRunResultOwnership(admission);
  assert.equal(resultOwnership.canApplyResult(), true);

  act(() => {
    harness.registry.retireRunsForThread(scope);
  });
  assert.equal(resultOwnership.canApplyResult(), false);
});

test("project retirement dismisses failed runs and exposes only public snapshots", async (t) => {
  const harness = renderRegistry();
  t.after(() => harness.view.unmount());
  let dismissed = 0;

  let admission!: ChatRunAdmission;
  act(() => {
    admission = harness.registry.admitThreadRun(scope, {
      blocksSameThreadSubmit: true,
      onFailureDismissed: () => {
        dismissed += 1;
      },
    });
  });
  act(() => {
    assert.equal(
      harness.registry.failRun(admission, new Error("visible failure")),
      true,
    );
  });

  await waitFor(() => {
    const visibleRun = harness.registry.visibleRunForScope(scope);
    assert.ok(visibleRun);
    assert.equal(visibleRun.blocksSameThreadSubmit, true);
    assert.equal(visibleRun.lifecycle, "failed");
    assert.equal("controller" in visibleRun, false);
  });
  assert.equal("controller" in harness.registry.runs[0]!, false);

  let retirements: ChatRunRetirement[] = [];
  act(() => {
    retirements = harness.registry.retireRunsForProject({
      apiUrl: scope.apiUrl,
      projectId: scope.projectId,
    });
  });
  assert.equal(retirements.length, 1);
  assert.equal(retirements[0]?.runId, admission.runId);
  assert.equal("controller" in retirements[0]!, false);
  assert.equal(dismissed, 1);

  await waitFor(() => {
    assert.equal(harness.registry.visibleRunForScope(scope), null);
  });
});
