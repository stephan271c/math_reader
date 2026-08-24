import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { createPendingSelection } from "@/lib/chat/scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import { pendingSelectionHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import {
  beginThreadInitialization,
  claimThreadOwnership,
  type ThreadOwnership,
} from "./thread-ownership";
import {
  createChatRuntimeCoordinator,
  type ChatNavigationIntent,
  type ChatRuntimeAppendMessage,
  type ChatRuntimeCoordinatorRuntimePort,
  type ChatRuntimeThreadPort,
  type SubmissionDraftRollback,
  type SubmissionSettlement,
} from "./chat-runtime-coordinator";
import type { AgentRuntimeSelection } from "./chat-model-selection";

const apiUrl = "http://api.test";
const projectId = "project-1";
const localThreadId = "local-1";
const remoteThreadId = canonicalThreadId(
  "11111111-1111-4111-8111-111111111111",
);
const candidateThreadId = canonicalThreadId(
  "22222222-2222-4222-8222-222222222222",
);
const workspaceState = {
  activeDocumentId: "document-1",
  openDocumentIds: ["document-1"],
  pageByDocumentId: { "document-1": 3 },
};

function pendingSelection(
  id: string,
  status: PendingSelectionEntry["status"] = "ready",
  documentId = "document-1",
  viewerDocumentId = "viewer-document-1",
): PendingSelectionEntry {
  const selection = createPendingSelection({
    identity: {
      type: "backend",
      backendDocumentId: documentId,
      viewerDocumentId,
    },
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
      },
    ],
    text: `Selection ${id}`,
  });
  return {
    backendDocumentId: documentId,
    highlightOwner: pendingSelectionHighlightOwnerKey(id),
    highlightRegions: [],
    id,
    rawSelection: selection,
    selection,
    status,
    viewerDocumentId,
  };
}

type ThreadFixture = Readonly<{
  appended: ChatRuntimeAppendMessage[];
  port: ChatRuntimeThreadPort;
  readText: () => string;
}>;

function threadFixture(
  initialText: string,
  options: Readonly<{
    appendError?: Error;
    canSend?: boolean;
    isRunning?: boolean;
    onAppend?: () => void;
    onSetText?: (text: string) => void;
  }> = {},
): ThreadFixture {
  let text = initialText;
  const appended: ChatRuntimeAppendMessage[] = [];
  return {
    appended,
    port: {
      append(message) {
        options.onAppend?.();
        if (options.appendError) throw options.appendError;
        appended.push(message);
      },
      composer: {
        getState: () => ({
          canSend: options.canSend ?? true,
          runConfig: {},
          text,
        }),
        setText(nextText) {
          text = nextText;
          options.onSetText?.(nextText);
        },
      },
      getState: () => ({ isRunning: options.isRunning ?? false }),
    },
    readText: () => text,
  };
}

function coordinatorFixture(
  options: Readonly<{
    initialize?: () => Promise<void>;
    projectId?: string;
    remoteThreadId?: string;
    navigationIntent?: ChatNavigationIntent;
    runtime?: ChatRuntimeCoordinatorRuntimePort | null;
    onSwitchToNewThread?: () => void;
    onSwitchToThread?: (threadId: string) => void;
    readAgentRuntimeSelection?: () => AgentRuntimeSelection | undefined;
    switchToNewThread?: () => Promise<void>;
    thread?: ThreadFixture;
    workspaceReady?: boolean;
  }> = {},
) {
  const thread = options.thread ?? threadFixture("Question");
  const ownerships = new Map<string, ThreadOwnership>();
  const scope = {
    apiUrl,
    projectId: options.projectId ?? projectId,
    threadId: options.remoteThreadId ?? null,
  };
  if (options.remoteThreadId) {
    ownerships.set(
      localThreadId,
      claimThreadOwnership(
        localThreadId,
        scope,
        canonicalThreadId(options.remoteThreadId),
      ),
    );
  }
  let mainItem = {
    id: localThreadId,
    remoteId: options.remoteThreadId,
    status: options.remoteThreadId ? "regular" : "new",
  };
  const runtime =
    options.runtime === undefined
      ? ({
          getMainItemState: () => mainItem,
          getSelectedThreadState: () => ({
            isRunning: false,
            messages: [],
          }),
          getThread: () => thread.port,
          getThreadItem: () => ({
            getState: () => mainItem,
            initialize:
              options.initialize ??
              (async () => {
                mainItem = { ...mainItem, remoteId: candidateThreadId };
              }),
          }),
          switchToNewThread:
            options.switchToNewThread ??
            (async () => {
              options.onSwitchToNewThread?.();
              mainItem = {
                id: "local-2",
                remoteId: undefined,
                status: "new",
              };
            }),
          switchToThread: async (threadId) => {
            options.onSwitchToThread?.(threadId);
            const canonicalId = canonicalThreadId(threadId);
            const ownership = [...ownerships.values()].find(
              (candidate) =>
                candidate.lifecycle.state === "ready" &&
                candidate.lifecycle.canonicalThreadId === canonicalId,
            );
            mainItem = {
              id: ownership?.localThreadId ?? canonicalId,
              remoteId: canonicalId,
              status: "regular",
            };
          },
        } satisfies ChatRuntimeCoordinatorRuntimePort)
      : options.runtime;
  const errors: Array<Readonly<{ message: string; error: unknown }>> = [];
  const draftRollbacks: SubmissionDraftRollback[] = [];
  const settlements: SubmissionSettlement[] = [];
  const claimOwnership = (
    targetLocalThreadId: string,
    owner: Readonly<{ apiUrl: string; projectId: string }>,
    canonicalId: ReturnType<typeof canonicalThreadId> | null,
  ) => {
    const ownership = claimThreadOwnership(
      targetLocalThreadId,
      owner,
      canonicalId,
      ownerships.get(targetLocalThreadId),
    );
    ownerships.set(targetLocalThreadId, ownership);
    return ownership;
  };
  const navigationIntent = {
    ...scope,
    generation: 0,
    threadId: scope.threadId ? canonicalThreadId(scope.threadId) : null,
  } satisfies ChatNavigationIntent;
  const readNavigationIntent = () =>
    options.navigationIntent ?? navigationIntent;
  const coordinator = createChatRuntimeCoordinator({
    claimOwnership,
    commitComposerText: (composer, text) => composer.setText(text),
    createCreationToken: () => "coordinator-creation-token",
    createSubmissionId: () => "coordinator-submission-id",
    getRuntime: () => runtime,
    logError: (message, error) => errors.push({ message, error }),
    ownershipForCanonical: (canonicalId) =>
      [...ownerships.values()].find(
        (ownership) =>
          ownership.lifecycle.state === "ready" &&
          ownership.lifecycle.canonicalThreadId === canonicalId,
      ) ?? null,
    readNavigationIntent,
    readAgentRuntimeSelection:
      options.readAgentRuntimeSelection ??
      (() => ({ modelRoute: null, reasoningEffort: null })),
    readScope: () => scope,
    readWorkspaceCapture: () =>
      options.workspaceReady === false
        ? null
        : { scope, payload: workspaceState },
    retainSubmissionDraft: (rollback) => draftRollbacks.push(rollback),
    reportSubmissionSettlement: (settlement) => settlements.push(settlement),
    threadOwnerships: ownerships,
  });
  return {
    coordinator,
    draftRollbacks,
    errors,
    ownerships,
    readNavigationIntent,
    runtime,
    settlements,
    thread,
  };
}

test("existing-thread submission clears before append and uses its admitted state", async () => {
  const events: string[] = [];
  const thread = threadFixture("  Question \n", {
    onAppend: () => events.push("append"),
    onSetText: (text) => events.push(`text:${text}`),
  });
  const fixture = coordinatorFixture({ remoteThreadId, thread });
  const initialPending: PendingSelectionEntry[] = [
    pendingSelection("initial"),
    {
      ...pendingSelection(
        "other-document-page",
        "ready",
        "document-2",
        "viewer-document-2",
      ),
      highlightRegions: [{ page_index: 14, bbox_2d: [5, 6, 7, 8] }],
    },
  ];
  const finalPending = [pendingSelection("final")];
  let pendingReads = 0;

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    onPreparedSubmission: ({ entries, scope, submissionId }) => {
      events.push(`handoff:${entries.map(({ id }) => id).join(",")}`);
      assert.deepEqual(entries, initialPending);
      assert.deepEqual(scope, { apiUrl, projectId, threadId: remoteThreadId });
      assert.equal(submissionId, "coordinator-submission-id");
    },
    readPendingSelections: () =>
      pendingReads++ === 0 ? initialPending : finalPending,
  });

  assert.deepEqual(result, {
    type: "submitted",
    threadId: remoteThreadId,
  });
  assert.equal(pendingReads, 1);
  assert.equal(fixture.thread.readText(), "");
  assert.deepEqual(events, [
    "handoff:initial,other-document-page",
    "text:",
    "append",
  ]);
  assert.equal(fixture.thread.appended.length, 1);
  assert.equal(fixture.thread.appended[0]?.content[0].text, "Question");
  assert.equal(
    "settings" in fixture.thread.appended[0]!.runConfig.custom.mathReader,
    false,
  );
  assert.equal(
    fixture.thread.appended[0]?.runConfig.custom.mathReader.selections[0]?.text,
    "Selection initial",
  );
  assert.equal(
    fixture.thread.appended[0]?.runConfig.custom.mathReader.selections[1]?.text,
    "Selection other-document-page",
  );
});

test("submission preserves admission failures without appending", async (t) => {
  await t.test("runtime opening", async () => {
    const fixture = coordinatorFixture({ runtime: null });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "blocked", reason: "opening" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
  await t.test("missing project", async () => {
    const fixture = coordinatorFixture({ projectId: "" });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "blocked", reason: "missing-project" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
  await t.test("unavailable runtime selection", async () => {
    const fixture = coordinatorFixture({
      readAgentRuntimeSelection: () => undefined,
    });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "blocked", reason: "model-unavailable" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
  await t.test("whitespace prompt", async () => {
    const fixture = coordinatorFixture({ thread: threadFixture("  \n ") });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "ignored" },
    );
    assert.equal(fixture.thread.readText(), "  \n ");
  });
  await t.test("resolving selection", async () => {
    const fixture = coordinatorFixture();
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [pendingSelection("pending", "resolving")],
      }),
      { type: "ignored" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
  await t.test("composer cannot send", async () => {
    const fixture = coordinatorFixture({
      remoteThreadId,
      thread: threadFixture("Question", { canSend: false }),
    });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "ignored" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
  await t.test("workspace not ready", async () => {
    const fixture = coordinatorFixture({
      remoteThreadId,
      workspaceReady: false,
    });
    assert.deepEqual(
      await fixture.coordinator.submitToLocalThread({
        localThreadId,
        readPendingSelections: () => [],
      }),
      { type: "blocked", reason: "workspace-not-ready" },
    );
    assert.equal(fixture.thread.readText(), "Question");
  });
});

test("initialization failure remains a retryable draft and does not append", async () => {
  const initializationError = new Error("Initialization failed");
  const fixture = coordinatorFixture({
    initialize: () => Promise.reject(initializationError),
  });

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    readPendingSelections: () => [],
  });

  assert.deepEqual(result, {
    type: "failed",
    error: initializationError,
    wasDraft: true,
  });
  assert.equal(fixture.thread.appended.length, 0);
  assert.equal(fixture.thread.readText(), "Question");
  assert.equal(
    fixture.ownerships.get(localThreadId)?.lifecycle.state,
    "initializing",
  );
});

test("submission reacquires the initiating local thread after initialization", async () => {
  const initialThread = threadFixture("Initial question");
  const finalThread = threadFixture("Final question");
  let initialized = false;
  let mainItem: { id: string; remoteId?: string; status: string } = {
    id: localThreadId,
    remoteId: undefined,
    status: "new",
  };
  const runtime = {
    getMainItemState: () => mainItem,
    getSelectedThreadState: () => ({ isRunning: false, messages: [] }),
    getThread: () => (initialized ? finalThread.port : initialThread.port),
    getThreadItem: () => ({
      getState: () => mainItem,
      async initialize() {
        initialized = true;
        mainItem = { ...mainItem, remoteId: candidateThreadId };
      },
    }),
    switchToNewThread: async () => undefined,
    switchToThread: async () => undefined,
  } satisfies ChatRuntimeCoordinatorRuntimePort;
  const fixture = coordinatorFixture({ runtime });

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    readPendingSelections: () => [],
  });

  assert.equal(result.type, "submitted");
  assert.equal(initialThread.appended.length, 0);
  assert.equal(initialThread.readText(), "Initial question");
  assert.equal(finalThread.appended[0]?.content[0].text, "Final question");
  assert.equal(finalThread.readText(), "");
});

test("draft promotion recaptures one atomic runtime selection after initialization", async () => {
  const selections: AgentRuntimeSelection[] = [
    {
      modelRoute: {
        providerSlug: "provider-before",
        remoteModelId: "model-before",
      },
      reasoningEffort: "high",
    },
    {
      modelRoute: {
        providerSlug: "provider-after",
        remoteModelId: "model-after",
      },
      reasoningEffort: "low",
    },
  ];
  let reads = 0;
  const fixture = coordinatorFixture({
    readAgentRuntimeSelection: () => selections[reads++],
  });

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    readPendingSelections: () => [],
  });

  assert.equal(result.type, "submitted");
  assert.equal(reads, 2);
  assert.deepEqual(
    fixture.thread.appended[0]?.runConfig.custom.mathReader.modelRoute,
    selections[1]?.modelRoute,
  );
  assert.equal(
    fixture.thread.appended[0]?.runConfig.custom.mathReader.reasoningEffort,
    "low",
  );
});

test("submission revalidates admission after initialization", async (t) => {
  async function submitWithFinalState(
    finalThread: ThreadFixture,
    readPendingSelections: () => readonly PendingSelectionEntry[] = () => [],
  ) {
    const initialThread = threadFixture("Initial question");
    let initialized = false;
    let releaseInitialization!: () => void;
    const initializationGate = new Promise<void>((resolve) => {
      releaseInitialization = resolve;
    });
    let mainItem: { id: string; remoteId?: string; status: string } = {
      id: localThreadId,
      remoteId: undefined,
      status: "new",
    };
    const runtime = {
      getMainItemState: () => mainItem,
      getSelectedThreadState: () => ({ isRunning: false, messages: [] }),
      getThread: () => (initialized ? finalThread.port : initialThread.port),
      getThreadItem: () => ({
        getState: () => mainItem,
        async initialize() {
          await initializationGate;
          initialized = true;
          mainItem = { ...mainItem, remoteId: candidateThreadId };
        },
      }),
      switchToNewThread: async () => undefined,
      switchToThread: async () => undefined,
    } satisfies ChatRuntimeCoordinatorRuntimePort;
    const fixture = coordinatorFixture({ runtime });
    const expectedFinalText = finalThread.readText();
    const pendingResult = fixture.coordinator.submitToLocalThread({
      localThreadId,
      readPendingSelections,
    });
    await Promise.resolve();
    releaseInitialization();
    const result = await pendingResult;
    assert.deepEqual(result, { type: "ignored" });
    assert.equal(initialThread.appended.length, 0);
    assert.equal(finalThread.appended.length, 0);
    assert.equal(finalThread.readText(), expectedFinalText);
  }

  await t.test("running thread", () =>
    submitWithFinalState(threadFixture("Final question", { isRunning: true })),
  );
  await t.test("composer cannot send", () =>
    submitWithFinalState(threadFixture("Final question", { canSend: false })),
  );
  await t.test("blank final prompt", () =>
    submitWithFinalState(threadFixture("   ")),
  );
  await t.test("resolving final selection", () => {
    let pendingReads = 0;
    return submitWithFinalState(threadFixture("Final question"), () =>
      pendingReads++ === 0 ? [] : [pendingSelection("final", "resolving")],
    );
  });
});

test("append failure preserves the composer and reports the original thread kind", async () => {
  const appendError = new Error("Append failed");
  const events: string[] = [];
  const fixture = coordinatorFixture({
    remoteThreadId,
    thread: threadFixture("Question", {
      appendError,
      onAppend: () => events.push("append"),
      onSetText: (text) => events.push(`text:${text}`),
    }),
  });

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    readPendingSelections: () => [],
  });

  assert.deepEqual(result, {
    type: "failed",
    error: appendError,
    wasDraft: false,
  });
  assert.equal(fixture.thread.readText(), "Question");
  assert.equal(fixture.thread.appended.length, 0);
  assert.deepEqual(events, ["text:", "append", "text:Question"]);
  assert.deepEqual(fixture.settlements, [
    {
      apiUrl,
      outcome: "rejected",
      projectId,
      submissionId: "coordinator-submission-id",
      threadId: remoteThreadId,
    },
  ]);
});

test("append failure does not overwrite text entered after the clear", async () => {
  const appendError = new Error("Append failed");
  const thread = threadFixture("Question", {
    appendError,
    onAppend: () => thread.port.composer.setText("Newer draft"),
  });
  const fixture = coordinatorFixture({ remoteThreadId, thread });

  const result = await fixture.coordinator.submitToLocalThread({
    localThreadId,
    readPendingSelections: () => [],
  });

  assert.deepEqual(result, {
    type: "failed",
    error: appendError,
    wasDraft: false,
  });
  assert.equal(fixture.thread.readText(), "Newer draft");
  assert.equal(fixture.thread.appended.length, 0);
});

test("draft navigation switches once and claims the selected draft", async () => {
  let switchCount = 0;
  const fixture = coordinatorFixture({
    remoteThreadId,
    onSwitchToNewThread: () => {
      switchCount += 1;
    },
  });
  const intent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: remoteThreadId,
  } satisfies ChatNavigationIntent;

  assert.equal(await fixture.coordinator.transitionToDraft(intent), "ready");
  assert.equal(switchCount, 1);
  assert.equal(fixture.ownerships.get("local-2")?.lifecycle.state, "draft");
});

test("draft navigation rescopes an empty singleton with one switch", async () => {
  let switchCount = 0;
  const fixture = coordinatorFixture({
    switchToNewThread: async () => {
      switchCount += 1;
    },
  });
  fixture.ownerships.set(
    localThreadId,
    claimThreadOwnership(
      localThreadId,
      { apiUrl: "http://prior-api.test", projectId: "prior-project" },
      null,
    ),
  );
  const intent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: null,
  } satisfies ChatNavigationIntent;

  assert.equal(await fixture.coordinator.transitionToDraft(intent), "ready");
  assert.equal(switchCount, 1);
  assert.equal(fixture.runtime?.getMainItemState().id, localThreadId);
  const ownership = fixture.ownerships.get(localThreadId);
  assert.deepEqual(ownership, {
    apiUrl,
    lifecycle: { state: "draft" },
    localThreadId,
    projectId,
  });
  assert.equal(
    ownership ? "canonicalThreadId" in ownership.lifecycle : true,
    false,
  );
  assert.equal(fixture.ownerships.size, 1);
});

test("draft navigation does not rescope an initializing empty singleton", async () => {
  let switchCount = 0;
  const fixture = coordinatorFixture({
    switchToNewThread: async () => {
      switchCount += 1;
    },
  });
  const initializationNavigationIntent = {
    generation: 7,
    visibleThreadId: null,
  };
  const initializingOwnership = beginThreadInitialization(
    claimThreadOwnership(
      localThreadId,
      { apiUrl: "http://prior-api.test", projectId: "prior-project" },
      null,
    ),
    "initializing-creation-token",
    initializationNavigationIntent,
    "Initializing question",
  );
  fixture.ownerships.set(localThreadId, initializingOwnership);
  const intent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: null,
  } satisfies ChatNavigationIntent;

  assert.equal(await fixture.coordinator.transitionToDraft(intent), "failed");
  assert.equal(switchCount, 1);
  assert.equal(fixture.runtime?.getMainItemState().id, localThreadId);
  assert.equal(fixture.ownerships.get(localThreadId), initializingOwnership);
  assert.deepEqual(initializingOwnership, {
    apiUrl: "http://prior-api.test",
    lifecycle: {
      creationToken: "initializing-creation-token",
      navigationIntent: initializationNavigationIntent,
      state: "initializing",
      title: "Initializing question",
      workspaceState: null,
    },
    localThreadId,
    projectId: "prior-project",
  });
  assert.equal(fixture.ownerships.has("local-2"), false);
  assert.equal(fixture.ownerships.size, 1);
  assert.equal(fixture.errors.length, 1);
  assert.equal(fixture.errors[0]?.message, "Failed to select a new chat draft");
  const error = fixture.errors[0]?.error;
  assert.ok(error instanceof Error);
  assert.equal(error.message, "The chat runtime did not select a new draft.");
});

test("superseded draft navigation restores the newer visible thread", async () => {
  const restoredThreadIds: string[] = [];
  const newerIntent = {
    apiUrl,
    generation: 1,
    projectId,
    threadId: remoteThreadId,
  } satisfies ChatNavigationIntent;
  const fixture = coordinatorFixture({
    navigationIntent: newerIntent,
    onSwitchToThread: (threadId) => restoredThreadIds.push(threadId),
    remoteThreadId,
  });
  const supersededIntent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: null,
  } satisfies ChatNavigationIntent;

  assert.equal(
    await fixture.coordinator.transitionToDraft(supersededIntent),
    "superseded",
  );
  assert.deepEqual(restoredThreadIds, [remoteThreadId]);
  assert.deepEqual(fixture.runtime?.getMainItemState(), {
    id: localThreadId,
    remoteId: remoteThreadId,
    status: "regular",
  });
  assert.equal(fixture.ownerships.has("local-2"), false);
  assert.equal(fixture.readNavigationIntent(), newerIntent);
});

test("an unavailable mounted main item fails without switching", async () => {
  const readError = new Error("Main item unavailable");
  let switchCount = 0;
  const runtime = {
    getMainItemState() {
      throw readError;
    },
    getSelectedThreadState: () => ({ isRunning: false, messages: [] }),
    getThread: () => threadFixture("Question").port,
    getThreadItem: () => ({
      getState: () => ({ id: localThreadId, status: "new" }),
      initialize: async () => undefined,
    }),
    switchToNewThread: async () => {
      switchCount += 1;
    },
    switchToThread: async () => undefined,
  } satisfies ChatRuntimeCoordinatorRuntimePort;
  const fixture = coordinatorFixture({ runtime });
  const intent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: null,
  } satisfies ChatNavigationIntent;

  assert.equal(await fixture.coordinator.transitionToDraft(intent), "failed");
  assert.equal(switchCount, 0);
  assert.deepEqual(fixture.errors, [
    { message: "Failed to select a new chat draft", error: readError },
  ]);
});

test("draft navigation reports a controlled switch failure", async () => {
  const switchError = new Error("Switch failed");
  let switchCount = 0;
  const fixture = coordinatorFixture({
    remoteThreadId,
    switchToNewThread: () => {
      switchCount += 1;
      return Promise.reject(switchError);
    },
  });
  const intent = {
    apiUrl,
    generation: 0,
    projectId,
    threadId: remoteThreadId,
  } satisfies ChatNavigationIntent;

  assert.equal(await fixture.coordinator.transitionToDraft(intent), "failed");
  assert.equal(switchCount, 1);
  assert.deepEqual(fixture.errors, [
    { message: "Failed to select a new chat draft", error: switchError },
  ]);
});
