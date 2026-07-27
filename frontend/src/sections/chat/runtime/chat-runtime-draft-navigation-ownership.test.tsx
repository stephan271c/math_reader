import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import test from "node:test";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import { queryKeys } from "@/lib/query-keys";

import {
  apiUrl,
  boundedWait,
  projectA,
  projectB,
  renderRuntimeHarness,
  type RuntimeHarness,
  threadA,
  threadB,
  threadC,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

function expectedCleanSettlementInvalidations(
  targetApiUrl: string,
  projectId: string,
  affectedDocumentIds: readonly string[] = [],
): unknown[][] {
  return [
    ...affectedDocumentIds.map((documentId) => [
      ...queryKeys.documentChatAnchors(targetApiUrl, documentId),
    ]),
    [...queryKeys.projectThreadsRoot(targetApiUrl, projectId)],
  ];
}

// Settlement cannot precede canonical initialization through the public
// runtime: request preparation resolves the canonical ID before transport
// starts. The provider's unresolved-local return therefore remains a bounded
// defensive guard; manufacturing private assistant-ui state to execute it
// would misrepresent the supported lifecycle.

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
  await user.click(send);
}

async function selectProjectThreadFromControls(
  container: HTMLElement,
  projectName: string,
  threadId: string,
): Promise<void> {
  const controls = within(container);
  fireEvent.click(await controls.findByRole("button", { name: projectName }));
  fireEvent.click(await controls.findByRole("button", { name: threadId }));
}

test(
  "assistant-ui remote fetch rejects a transient local id before backend access",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );

    const harnessFetch = globalThis.fetch;
    const backendRequests: string[] = [];
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      backendRequests.push(request.url);
      return harnessFetch(input, init);
    };
    let rejection: unknown;
    try {
      await act(async () => {
        try {
          await sessionRuntime.actions.switchToThread(
            "__LOCALID_untrusted-framework-id",
          );
        } catch (error) {
          rejection = error;
        }
      });
    } finally {
      globalThis.fetch = harnessFetch;
    }

    assert.ok(rejection instanceof Error);
    assert.match(rejection.message, /initialization did not settle/);
    assert.deepEqual(backendRequests, []);
    assert.equal(
      sessionRuntime.observation.getSelectedThread().remoteThreadId,
      threadA,
    );
  },
);

test(
  "selected submit invalidates each affected document anchor query once",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialDocumentAnchors: [
        { anchors: [], documentId: "doc-1" },
        { anchors: [], documentId: "doc-2" },
        { anchors: [], documentId: "doc-unaffected" },
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await act(async () => {
      runtime.actions.appendRunToSelected("Question with selections", {
        selections: [
          { document_id: "doc-1", pages: [], text: "First" },
          { document_id: "doc-2", pages: [], text: "Second" },
          { document_id: "doc-1", pages: [], text: "Same document again" },
        ],
        settings: {},
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitForStream(harness, threadA);
    const request = harness.streamBodies.at(-1);
    assert.ok(request && request.trigger === "submit-message");
    assert.ok(request.selections);
    assert.deepEqual(
      request.selections.map(({ document_id }) => document_id),
      ["doc-1", "doc-2", "doc-1"],
    );
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectA, [
          "doc-1",
          "doc-2",
        ]),
      );
    }, boundedWait);
  },
);

test(
  "threadless project B waits for A acknowledgement and owns its singleton draft",
  { timeout: 5_000 },
  async (t) => {
    const workspaceA = {
      activeDocumentId: "project-a-active-document",
      openDocumentIds: [
        "project-a-active-document",
        "project-a-secondary-document",
      ],
      pageByDocumentId: {
        "project-a-active-document": 2,
        "project-a-secondary-document": 11,
      },
    };
    const workspaceB = {
      activeDocumentId: "project-b-active-document",
      openDocumentIds: [
        "project-b-active-document",
        "project-b-secondary-document",
      ],
      pageByDocumentId: {
        "project-b-active-document": 5,
        "project-b-secondary-document": 17,
      },
    };
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
      workspaceStateForCapture: (_captureNumber, projectId) =>
        projectId === projectA ? workspaceA : workspaceB,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Project A draft");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalA = harness.createRequests[0]!.threadId;

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(harness.snapshot().localThreadId, localA);
    }, boundedWait);
    assert.equal(harness.createRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => harness.releaseInitialization());
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.notEqual(harness.snapshot().localThreadId, localA);
      assert.equal(
        first.controller.observation.getSelectedThread().remoteThreadId,
        undefined,
      );
    }, boundedWait);
    await waitForStream(harness, canonicalA);
    assert.deepEqual(harness.navigationAttempts, []);

    await submitComposer(harness, "Project B draft");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 2),
      boundedWait,
    );
    assert.equal(harness.createRequests[1]!.projectId, projectB);
    assert.notEqual(
      harness.createRequests[1]!.idempotencyKey,
      harness.createRequests[0]!.idempotencyKey,
    );
    const canonicalB = harness.createRequests[1]!.threadId;
    await waitForStream(harness, canonicalB);
    assert.deepEqual(harness.streamRequests, [
      { bodyThreadId: canonicalA, pathThreadId: canonicalA },
      { bodyThreadId: canonicalB, pathThreadId: canonicalB },
    ]);
    const [streamA, streamB] = harness.streamBodies;
    assert.equal(streamA?.trigger, "submit-message");
    assert.equal(streamB?.trigger, "submit-message");
    if (streamA?.trigger !== "submit-message") {
      assert.fail("Expected project A submit request");
    }
    if (streamB?.trigger !== "submit-message") {
      assert.fail("Expected project B submit request");
    }
    const initializationWorkspaceA =
      harness.createRequests[0]!.body.workspaceState;
    const initializationWorkspaceB =
      harness.createRequests[1]!.body.workspaceState;
    assert.ok(initializationWorkspaceA);
    assert.ok(initializationWorkspaceB);
    assert.deepEqual(initializationWorkspaceA, workspaceA);
    assert.deepEqual(streamA.workspaceState, workspaceA);
    assert.deepEqual(initializationWorkspaceB, workspaceB);
    assert.deepEqual(streamB.workspaceState, workspaceB);
    for (const documentId of workspaceA.openDocumentIds) {
      assert.equal(
        initializationWorkspaceB.openDocumentIds.includes(documentId),
        false,
      );
      assert.equal(
        documentId in initializationWorkspaceB.pageByDocumentId,
        false,
      );
      assert.equal(
        streamB.workspaceState.openDocumentIds.includes(documentId),
        false,
      );
      assert.equal(
        documentId in streamB.workspaceState.pageByDocumentId,
        false,
      );
    }
    for (const page of Object.values(workspaceA.pageByDocumentId)) {
      assert.equal(
        Object.values(initializationWorkspaceB.pageByDocumentId).includes(page),
        false,
      );
      assert.equal(
        Object.values(streamB.workspaceState.pageByDocumentId).includes(page),
        false,
      );
    }
    assert.equal(harness.aborted.has(canonicalA), false);

    await act(async () => {
      harness.stream(canonicalA).finish();
      harness.stream(canonicalB).finish();
    });
    await waitForStopped(first.controller, [canonicalA, canonicalB]);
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
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    assert.equal(harness.createRequests[0]!.projectId, projectB);
    const canonicalB = harness.createRequests[0]!.threadId;
    await waitForStream(harness, canonicalB);
    await act(async () => harness.stream(canonicalB).finish());
    await waitForStopped(draft.controller, [canonicalB]);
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
      () => assert.equal(harness.createRequests.length, 1),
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
    assert.equal(
      first.controller.observation.getThreadList().newThreadId,
      localA,
    );
    assert.equal(harness.createRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.deepEqual(harness.routeUpdates, []);
    await act(async () => Promise.resolve());
    assert.deepEqual(unhandled, []);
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
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.createRequests[0].threadId;

    await selectProjectThreadFromControls(
      harness.container,
      "Project A",
      threadB,
    );
    await waitForRemoteThread(harness, threadB);
    const localThreadB = harness.snapshot().localThreadId;
    await act(async () => {
      initial.controller.actions.setComposerText(
        localThreadB,
        "B composer sentinel",
      );
    });
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    const observedText = (threadId: string) =>
      initial.controller.observation
        .getThread(threadId)
        .messages.map((message) =>
          message.content
            .map((part) => (part.type === "text" ? part.text : ""))
            .join(""),
        )
        .join("|");
    const threadAState =
      initial.controller.observation.getThread(canonicalThreadId);
    const threadBState = initial.controller.observation.getThread(localThreadB);
    assert.equal(harness.snapshot().projectId, projectA);
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadB,
    );
    assert.deepEqual(harness.postThreadIds, [canonicalThreadId]);
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(
      request.message.parts[0]?.text,
      "Initialize A before selecting B",
    );
    assert.equal(threadAState.composer.text, "");
    assert.doesNotMatch(
      observedText(localThreadB),
      /Initialize A before selecting B/,
    );
    assert.equal(threadBState.composer.text, "B composer sentinel");
    assert.equal(threadBState.isRunning, false);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), threadB);
    assert.equal(
      initial.controller.observation.getThread(canonicalThreadId).isRunning,
      true,
    );
    assert.equal(harness.aborted.has(canonicalThreadId), false);

    const readerSettlementsBeforeFinish =
      harness.streamReaderSettlementCount(canonicalThreadId);
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadId]);
    await waitFor(() => {
      assert.ok(
        harness.streamReaderSettlementCount(canonicalThreadId) >
          readerSettlementsBeforeFinish,
      );
    }, boundedWait);
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadB,
    );
    assert.equal(
      initial.controller.observation.getThread(localThreadB).composer.text,
      "B composer sentinel",
    );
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
      () => assert.equal(harness.createRequests.length, 1),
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
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadC,
    );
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
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.createRequests[0].threadId;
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
          event === `create:${canonicalThreadId}` ||
          event === `post:${canonicalThreadId}` ||
          event === `navigate:${canonicalThreadId}`,
      ),
      [
        `create:${canonicalThreadId}`,
        `post:${canonicalThreadId}`,
        `navigate:${canonicalThreadId}`,
      ],
    );

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadId]);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
