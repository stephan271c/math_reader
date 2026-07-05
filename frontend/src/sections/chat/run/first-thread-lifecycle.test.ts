import assert from "node:assert/strict";
import { test } from "node:test";

import type { ActiveThreadChatRun } from "@/sections/chat/run/chat-run-lifecycle";
import {
  createFirstThreadAnchorOwnership,
  createFirstThreadLifecycle,
  firstThreadCreationCanContinue,
  firstThreadDraftCanBePublished,
  firstThreadOwnerHasActiveRequest,
  firstThreadOwnerRun,
  firstThreadOwnerSubmittedText,
  promoteFirstThreadOwner,
  releaseFirstThreadOwner,
  releaseFirstThreadRun,
  startFirstThreadOwner,
  type NoThreadChatRunScope,
} from "./first-thread-lifecycle";

const draftScope: NoThreadChatRunScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: null,
};

function activeRun(threadId: string): ActiveThreadChatRun {
  return {
    controller: new AbortController(),
    error: null,
    releaseState: { failureDismissed: false, released: false },
    scope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId,
    },
  };
}

test("first-thread owner carries draft, stream, and anchor authorization through promotion", () => {
  let lifecycle = createFirstThreadLifecycle();
  const started = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "first prompt",
  });
  lifecycle = started.lifecycle;

  assert.equal(
    firstThreadCreationCanContinue(lifecycle, started.owner, draftScope),
    true,
  );

  const run = activeRun("thread-1");
  const promoted = promoteFirstThreadOwner(lifecycle, started.owner, {
    run,
    threadScope: run.scope,
  });
  lifecycle = promoted.lifecycle;
  assert.ok(promoted.owner);

  assert.equal(
    firstThreadCreationCanContinue(lifecycle, started.owner, draftScope),
    false,
  );
  assert.equal(firstThreadOwnerRun(lifecycle, started.owner), run);
  assert.equal(
    firstThreadOwnerSubmittedText(lifecycle, started.owner),
    "first prompt",
  );

  const lifecycleRef = { current: lifecycle };
  const anchorOwnership = createFirstThreadAnchorOwnership(
    lifecycleRef,
    started.owner,
    run.scope,
  );
  assert.equal(anchorOwnership.canApplyResult(), true);
  assert.equal(
    firstThreadDraftCanBePublished(lifecycle, started.owner, draftScope),
    true,
  );

  lifecycle = releaseFirstThreadRun(lifecycle, started.owner, "finish");
  lifecycleRef.current = lifecycle;
  assert.equal(firstThreadOwnerRun(lifecycle, started.owner), null);
  assert.equal(anchorOwnership.canApplyResult(), true);

  const released = releaseFirstThreadOwner(lifecycle, started.owner, {
    retireAnchor: false,
  });
  lifecycle = released.lifecycle;
  lifecycleRef.current = lifecycle;
  assert.equal(
    firstThreadOwnerHasActiveRequest(lifecycle, started.owner),
    false,
  );
  assert.equal(firstThreadOwnerRun(lifecycle, started.owner), null);
  assert.equal(firstThreadOwnerSubmittedText(lifecycle, started.owner), null);
  assert.equal(anchorOwnership.canApplyResult(), true);
});

test("starting another first-thread owner does not supersede an existing owner", () => {
  let lifecycle = createFirstThreadLifecycle();
  const first = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "old prompt",
  });
  lifecycle = first.lifecycle;
  const firstRun = activeRun("thread-old");
  const firstPromotion = promoteFirstThreadOwner(lifecycle, first.owner, {
    run: firstRun,
    threadScope: firstRun.scope,
  });
  lifecycle = firstPromotion.lifecycle;
  assert.ok(firstPromotion.owner);

  const lifecycleRef = { current: lifecycle };
  const firstAnchorOwnership = createFirstThreadAnchorOwnership(
    lifecycleRef,
    firstPromotion.owner,
    firstRun.scope,
  );
  assert.equal(firstAnchorOwnership.canApplyResult(), true);

  const second = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "new prompt",
  });
  lifecycle = second.lifecycle;
  lifecycleRef.current = lifecycle;

  assert.equal(
    firstThreadCreationCanContinue(lifecycle, first.owner, draftScope),
    false,
  );
  assert.equal(firstThreadOwnerRun(lifecycle, first.owner), firstRun);
  assert.equal(firstAnchorOwnership.canApplyResult(), true);
  assert.equal(
    firstThreadDraftCanBePublished(lifecycle, firstPromotion.owner, draftScope),
    true,
  );
  assert.equal(
    firstThreadCreationCanContinue(lifecycle, second.owner, draftScope),
    true,
  );
});

test("stale promoted owner cannot authorize run or retired anchor after release", () => {
  let lifecycle = createFirstThreadLifecycle();
  const started = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "prompt",
  });
  lifecycle = started.lifecycle;
  const run = activeRun("thread-1");
  const promoted = promoteFirstThreadOwner(lifecycle, started.owner, {
    run,
    threadScope: run.scope,
  });
  lifecycle = promoted.lifecycle;
  assert.ok(promoted.owner);

  const lifecycleRef = { current: lifecycle };
  const anchorOwnership = createFirstThreadAnchorOwnership(
    lifecycleRef,
    promoted.owner,
    run.scope,
  );
  assert.equal(firstThreadOwnerRun(lifecycle, promoted.owner), run);
  assert.equal(anchorOwnership.canApplyResult(), true);

  const released = releaseFirstThreadOwner(lifecycle, promoted.owner, {
    retireAnchor: true,
  });
  lifecycle = released.lifecycle;
  lifecycleRef.current = lifecycle;

  assert.equal(
    firstThreadOwnerHasActiveRequest(lifecycle, promoted.owner),
    false,
  );
  assert.equal(firstThreadOwnerRun(lifecycle, promoted.owner), null);
  assert.equal(anchorOwnership.canApplyResult(), false);
});

test("releasing a creating owner returns the controller without aborting it", () => {
  let lifecycle = createFirstThreadLifecycle();
  const createController = new AbortController();
  const started = startFirstThreadOwner(lifecycle, {
    createController,
    draftScope,
    submittedText: "prompt",
  });
  lifecycle = started.lifecycle;

  const released = releaseFirstThreadOwner(lifecycle, started.owner, {
    retireAnchor: true,
  });

  assert.equal(released.controllerToAbort, createController);
  assert.equal(createController.signal.aborted, false);
  assert.equal(
    firstThreadOwnerHasActiveRequest(released.lifecycle, started.owner),
    false,
  );
});

test("promotion only succeeds while the matching owner is currently creating", () => {
  let lifecycle = createFirstThreadLifecycle();
  const started = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "prompt",
  });
  lifecycle = started.lifecycle;
  const firstRun = activeRun("thread-1");
  const promoted = promoteFirstThreadOwner(lifecycle, started.owner, {
    run: firstRun,
    threadScope: firstRun.scope,
  });
  lifecycle = promoted.lifecycle;
  assert.ok(promoted.owner);

  const secondRun = activeRun("thread-2");
  const repeatedPromotion = promoteFirstThreadOwner(lifecycle, started.owner, {
    run: secondRun,
    threadScope: secondRun.scope,
  });
  assert.equal(repeatedPromotion.owner, null);
  assert.equal(firstThreadOwnerRun(lifecycle, started.owner), firstRun);

  const released = releaseFirstThreadOwner(lifecycle, started.owner, {
    retireAnchor: true,
  });
  lifecycle = released.lifecycle;
  const promotionAfterRelease = promoteFirstThreadOwner(
    lifecycle,
    started.owner,
    {
      run: secondRun,
      threadScope: secondRun.scope,
    },
  );
  assert.equal(promotionAfterRelease.owner, null);

  const next = startFirstThreadOwner(lifecycle, {
    createController: new AbortController(),
    draftScope,
    submittedText: "next prompt",
  });
  lifecycle = next.lifecycle;
  const stalePromotion = promoteFirstThreadOwner(lifecycle, started.owner, {
    run: secondRun,
    threadScope: secondRun.scope,
  });
  assert.equal(stalePromotion.owner, null);
});
