import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  apiUrl,
  appendRun,
  boundedWait,
  projectA,
  projectB,
  renderRuntimeHarness,
  type RuntimeHarness,
  selectHarnessRoute,
  selectedMessageText,
  threadA,
  threadB,
  threadC,
  waitForRemoteThread,
  waitForRunning,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

async function submitComposer(
  harness: RuntimeHarness,
  text: string,
): Promise<void> {
  const { container } = harness;
  await waitFor(
    () => assert.equal(harness.pendingQueryCount(), 0),
    boundedWait,
  );
  const panel = within(container);
  if (panel.queryByRole("heading", { name: "Projects" })) {
    await panel.findByRole("button", { name: "Project A" });
  }
  let composer!: HTMLTextAreaElement;
  await waitFor(() => {
    composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    assert.equal(composer.disabled, false);
    composer.focus();
    assert.equal(document.activeElement, composer);
  }, boundedWait);
  const user = userEvent.setup();
  if (composer.value) await user.clear(composer);
  await user.type(composer, text);
  assert.equal(composer.value, text);
  let send!: HTMLButtonElement;
  await waitFor(() => {
    send = panel.getByRole("button", { name: "Send" }) as HTMLButtonElement;
    assert.equal(send.disabled, false);
  }, boundedWait);
  fireEvent.click(send);
}

async function selectProjectThreadFromControls(
  container: HTMLElement,
  projectName: string,
  threadId: string,
): Promise<void> {
  const controls = within(container);
  fireEvent.click(
    await controls.findByRole("button", { name: projectName }),
  );
  fireEvent.click(await controls.findByRole("button", { name: threadId }));
}

test(
  "same-project A to B navigation retains two independently progressing streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const first = await waitForRemoteThread(harness, threadA);
    const sessionRuntime = first.runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      harness.stream(threadA).pushText("A retained");
      harness.stream(threadB).pushText("B complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A retained/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /B complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadB,
      );
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadB]);
    assert.ok(
      harness.runtimeIdentities.every((runtime) => runtime === sessionRuntime),
    );
  },
);

test(
  "cross-project A to C navigation retains concurrent streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadC,
      );
    }, boundedWait);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);

    await act(async () => {
      harness.stream(threadA).pushText("A across projects");
      harness.stream(threadC).pushText("C complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A across projects/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /C complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.threads.mainItem.getState().remoteId,
        threadC,
      );
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadC]);
    assert.ok(
      harness.runtimeIdentities.every((runtime) => runtime === sessionRuntime),
    );
  },
);

test(
  "thread deletion cancels its exact running target before delete and leaves the survivor live",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    const current = await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      await current.deleteThread({
        apiUrl,
        projectId: projectA,
        threadId: threadA,
      });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(
      sessionRuntime.threads.getById(threadB).getState().isRunning,
      true,
    );
    assert.deepEqual(harness.aborted, new Set([threadA]));
    assert.ok(harness.events.indexOf(`abort:${threadA}`) >= 0);
    assert.ok(
      harness.events.indexOf(`abort:${threadA}`) <
        harness.events.indexOf(`delete:${threadA}`),
    );

    await act(async () => {
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadB]);
  },
);

test(
  "project cancellation aborts only that project's runs and leaves another project live",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .runtime;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    const current = await waitForRemoteThread(harness, threadC);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);

    await act(async () => {
      current.actions.cancelProjectRuns({ apiUrl, projectId: projectA });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(
      sessionRuntime.threads.getById(threadC).getState().isRunning,
      true,
    );
    assert.deepEqual(harness.aborted, new Set([threadA]));

    await act(async () => {
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadC]);
  },
);

test(
  "queued New Chat waits for A acknowledgement, then selects B before A streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Draft A");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalA = harness.putRequests[0]!.threadId;

    fireEvent.click(
      within(harness.container).getByRole("button", { name: "New chat" }),
    );
    await act(async () => Promise.resolve());
    assert.equal(harness.snapshot().localThreadId, localA);
    assert.equal(harness.putRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      assert.notEqual(harness.snapshot().localThreadId, localA);
      assert.equal(
        first.runtime.threads.mainItem.getState().remoteId,
        undefined,
      );
    }, boundedWait);
    await waitForStream(harness, canonicalA);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.aborted.has(canonicalA), false);

    await submitComposer(harness, "Draft B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 2),
      boundedWait,
    );
    const canonicalB = harness.putRequests[1]!.threadId;
    assert.notEqual(canonicalA, canonicalB);
    await waitForStream(harness, canonicalB);

    await act(async () => {
      harness.stream(canonicalA).pushText("A retained offscreen");
      harness.stream(canonicalB).pushText("B visible");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(first.runtime), /B visible/);
      assert.doesNotMatch(
        selectedMessageText(first.runtime),
        /A retained offscreen/,
      );
    }, boundedWait);

    const controls = within(harness.container);
    fireEvent.click(
      await controls.findByRole("button", { name: "Project A" }),
    );
    fireEvent.click(
      await controls.findByRole("button", { name: canonicalA }),
    );
    await waitFor(() => {
      assert.equal(
        first.runtime.threads.mainItem.getState().remoteId,
        canonicalA,
      );
      assert.match(selectedMessageText(first.runtime), /A retained offscreen/);
    }, boundedWait);
    await act(async () => {
      harness.stream(canonicalA).finish();
      harness.stream(canonicalB).finish();
    });
    await waitForStopped(first.runtime, [canonicalA, canonicalB]);
  },
);

test(
  "threadless project B waits for A acknowledgement and owns its singleton draft",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
      workspaceStateForCapture: (_captureNumber, projectId) => ({
        activeDocumentId: `${projectId}-document`,
        openDocumentIds: [`${projectId}-document`],
        pageByDocumentId: { [`${projectId}-document`]: 1 },
      }),
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Project A draft");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalA = harness.putRequests[0]!.threadId;

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(harness.snapshot().localThreadId, localA);
    }, boundedWait);
    assert.equal(harness.putRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => harness.releaseInitialization());
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.notEqual(harness.snapshot().localThreadId, localA);
      assert.equal(
        first.runtime.threads.mainItem.getState().remoteId,
        undefined,
      );
    }, boundedWait);
    await waitForStream(harness, canonicalA);
    assert.deepEqual(harness.navigationAttempts, []);

    await submitComposer(harness, "Project B draft");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 2),
      boundedWait,
    );
    assert.equal(harness.putRequests[1]!.projectId, projectB);
    const canonicalB = harness.putRequests[1]!.threadId;
    await waitForStream(harness, canonicalB);
    assert.deepEqual(harness.streamRequests, [
      { bodyThreadId: canonicalA, pathThreadId: canonicalA },
      { bodyThreadId: canonicalB, pathThreadId: canonicalB },
    ]);
    assert.deepEqual(
      harness.streamBodies.map((request) => {
        assert.equal(request.trigger, "submit-message");
        if (request.trigger !== "submit-message") {
          assert.fail("Expected submit request");
        }
        return request.workspaceState;
      }),
      [
        {
          activeDocumentId: "project-a-document",
          openDocumentIds: ["project-a-document"],
          pageByDocumentId: { "project-a-document": 1 },
        },
        {
          activeDocumentId: "project-b-document",
          openDocumentIds: ["project-b-document"],
          pageByDocumentId: { "project-b-document": 1 },
        },
      ],
    );
    assert.equal(harness.aborted.has(canonicalA), false);

    await act(async () => {
      harness.stream(canonicalA).finish();
      harness.stream(canonicalB).finish();
    });
    await waitForStopped(first.runtime, [canonicalA, canonicalB]);
  },
);

test(
  "an untouched empty singleton draft is re-scoped to project B",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const localDraft = harness.snapshot().localThreadId;

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(harness.snapshot().localThreadId, localDraft);
    }, boundedWait);
    const draft = harness.snapshot();
    await submitComposer(harness, "Owned by project B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    assert.equal(harness.putRequests[0]!.projectId, projectB);
    const canonicalB = harness.putRequests[0]!.threadId;
    await waitForStream(harness, canonicalB);
    await act(async () => harness.stream(canonicalB).finish());
    await waitForStopped(draft.runtime, [canonicalB]);
  },
);

test(
  "initialization failure keeps A selected and does not manufacture queued B",
  { timeout: 5_000 },
  async (t) => {
    const unhandled: unknown[] = [];
    const onUnhandled = (error: unknown) => unhandled.push(error);
    process.on("unhandledRejection", onUnhandled);
    t.after(() => process.off("unhandledRejection", onUnhandled));
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      failInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderToaster: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Failing draft A");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    fireEvent.click(
      within(harness.container).getByRole("button", { name: "New chat" }),
    );

    await act(async () => {
      harness.releaseInitialization();
    });
    await within(document.body).findByText("Unable to start this chat.");
    assert.equal(harness.snapshot().localThreadId, localA);
    assert.equal(first.runtime.threads.getState().newThreadId, localA);
    assert.equal(harness.putRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.deepEqual(harness.routeUpdates, []);
    await act(async () => Promise.resolve());
    assert.deepEqual(unhandled, []);
  },
);

test(
  "delayed initialization auto-selects the canonical thread while its draft remains selected",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize under A");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const initialization = harness.putRequests[0];
    assert.equal(initialization.projectId, projectA);

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectA);
      assert.equal(
        harness.snapshot().runtime.threads.mainItem.getState().remoteId,
        initialization.threadId,
      );
    }, boundedWait);

    assert.deepEqual(
      harness.routeUpdates.map((params) => ({
        projectId: params.get("projectId"),
        threadId: params.get("threadId"),
      })),
      [{ projectId: projectA, threadId: initialization.threadId }],
    );
    await waitFor(
      () => assert.deepEqual(harness.postThreadIds, [initialization.threadId]),
      boundedWait,
    );
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: initialization.threadId,
        pathThreadId: initialization.threadId,
      },
    ]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `put:${initialization.threadId}` ||
          event === `post:${initialization.threadId}` ||
          event === `navigate:${initialization.threadId}`,
      ),
      [
        `put:${initialization.threadId}`,
        `post:${initialization.threadId}`,
        `navigate:${initialization.threadId}`,
      ],
    );
    assert.doesNotMatch(initialization.threadId, /^__LOCALID_/);
    await act(async () => {
      harness.stream(initialization.threadId).finish();
    });
    await waitForStopped(initial.runtime, [initialization.threadId]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
  },
);

test(
  "a draft created after a project route change settles the owning project history",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const draft = harness.snapshot();
    await submitComposer(harness, "Initialize under B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;
    assert.equal(harness.putRequests[0].projectId, projectB);
    await waitForStream(harness, canonicalThreadId);
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.runtime, [canonicalThreadId]);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys
          .slice(invalidationsBeforeFinish)
          .filter((key) => key[2] === "projects" && key[4] === "threads"),
        [["backend", apiUrl, "projects", projectB, "threads"]],
      );
    }, boundedWait);
  },
);

test(
  "selecting another same-project thread before initialization settles preserves the newer route",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize A before selecting B");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;

    await selectProjectThreadFromControls(
      harness.container,
      "Project A",
      threadB,
    );
    await waitForRemoteThread(harness, threadB);
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    assert.equal(harness.snapshot().projectId, projectA);
    assert.equal(initial.runtime.threads.mainItem.getState().remoteId, threadB);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), threadB);
    assert.equal(
      initial.runtime.threads.getById(canonicalThreadId).getState().isRunning,
      true,
    );
    assert.equal(harness.aborted.has(canonicalThreadId), false);

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.runtime, [canonicalThreadId]);
  },
);

test(
  "initialization failure after navigation cannot steal the newer route",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      failInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
      renderToaster: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Failed delayed initialization");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );

    await selectProjectThreadFromControls(
      harness.container,
      "Project B",
      threadC,
    );
    await waitForRemoteThread(harness, threadC);
    await act(async () => {
      harness.releaseInitialization();
    });
    await within(document.body).findByText("Unable to start this chat.");

    assert.equal(harness.snapshot().projectId, projectB);
    assert.equal(initial.runtime.threads.mainItem.getState().remoteId, threadC);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.routeUpdates.at(-1)?.get("projectId"), projectB);
    assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), threadC);
    assert.deepEqual(harness.postThreadIds, []);
  },
);

test(
  "navigation rejection cannot block active-draft initialization or leak an unhandled rejection",
  { timeout: 5_000 },
  async (t) => {
    const originalConsoleError = console.error;
    const reportedNavigationErrors: unknown[][] = [];
    console.error = (...args: unknown[]) => {
      reportedNavigationErrors.push(args);
    };
    t.after(() => {
      console.error = originalConsoleError;
    });

    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      gateNavigation: true,
      initialProjectId: projectA,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize despite rejected navigation");
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.putRequests[0].threadId;
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(harness.routeUpdates, []);
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: canonicalThreadId,
        pathThreadId: canonicalThreadId,
      },
    ]);
    assert.doesNotMatch(canonicalThreadId, /^__LOCALID_/);
    assert.equal(harness.snapshot().projectId, projectA);

    await act(async () => {
      harness.rejectNavigation();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(reportedNavigationErrors.length, 1);
      assert.equal(
        reportedNavigationErrors[0][0],
        "Failed to navigate to initialized chat thread",
      );
    }, boundedWait);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `put:${canonicalThreadId}` ||
          event === `post:${canonicalThreadId}` ||
          event === `navigate:${canonicalThreadId}`,
      ),
      [
        `put:${canonicalThreadId}`,
        `post:${canonicalThreadId}`,
        `navigate:${canonicalThreadId}`,
      ],
    );

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.runtime, [canonicalThreadId]);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
  },
);

for (const failure of [
  {
    code: "stale_edit_target",
    message: "That edit target is stale. Refresh and try again.",
  },
  {
    code: "stale_regeneration_target",
    message: "That regeneration target is stale. Refresh and try again.",
  },
  {
    code: "checkpoint_unavailable",
    message: "That checkpoint is no longer available.",
  },
] as const) {
  test(
    `pre-stream ${failure.code} renders once without an external message binding`,
    { timeout: 5_000 },
    async (t) => {
      const harness = renderRuntimeHarness(t, {
        initialProjectId: projectA,
        initialThreadId: threadA,
        renderMessages: true,
        streamError: {
          ...failure,
          details: {
            canonical_checkpoint: { secret: "checkpoint-secret" },
            prompt: "private prompt",
            provider: "private-provider",
            stack: "private stack",
          },
        },
      });
      const runtime = (await waitForRemoteThread(harness, threadA)).runtime;

      await appendRun(runtime, `Trigger ${failure.code}`);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, `${failure.message}Retry`);
      }, boundedWait);
      await waitForStopped(runtime, [threadA]);
      await waitFor(() => {
        assert.equal(
          harness.container.querySelectorAll('[role="alert"]').length,
          1,
        );
      }, boundedWait);
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /checkpoint-secret/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private prompt/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private-provider/,
      );
      assert.doesNotMatch(harness.container.textContent ?? "", /private stack/);

      await selectHarnessRoute(harness, projectA, threadB);
      await waitForRemoteThread(harness, threadB);
      assert.equal(
        harness.container.querySelectorAll('[role="alert"]').length,
        0,
      );
      await selectHarnessRoute(harness, projectA, threadA);
      await waitForRemoteThread(harness, threadA);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, `${failure.message}Retry`);
      }, boundedWait);
    },
  );
}
