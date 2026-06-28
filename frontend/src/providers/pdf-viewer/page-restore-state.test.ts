import assert from "node:assert/strict";
import test from "node:test";

import {
  PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  clearExpiredPageOneGuard,
  clearPageOneGuardIfCurrent,
  createPageRestoreState,
  pageRestoreSeed,
  pendingPageRestoreTarget,
  recordReportedPage,
  recordSuccessfulPageRestore,
  requestPageRestore,
  shouldRetryPendingPageRestore,
  type PageRestoreTimingOptions,
} from "./page-restore-state";

function browserTime(nowMs: number): PageRestoreTimingOptions {
  return {
    nowMs,
    armPageOneGuard: true,
  };
}

function serverTime(nowMs: number): PageRestoreTimingOptions {
  return {
    nowMs,
    armPageOneGuard: false,
  };
}

test("restore requests record a pending target and arm the page-one guard for pages after one", () => {
  const state = requestPageRestore(3, browserTime(10));

  assert.deepEqual(state, {
    pendingPageNumber: 3,
    pageOneGuard: {
      restoredPageNumber: 3,
      expiresAtMs: 10 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
    },
  });
});

test("restore requests for page one and non-browser restores clear the page-one guard", () => {
  assert.deepEqual(requestPageRestore(1, browserTime(10)), {
    pendingPageNumber: 1,
    pageOneGuard: null,
  });
  assert.deepEqual(requestPageRestore(3, serverTime(10)), {
    pendingPageNumber: 3,
    pageOneGuard: null,
  });
});

test("successful restore attempts preserve pending target and replace the guard", () => {
  const requested = requestPageRestore(4, browserTime(0));
  const restored = recordSuccessfulPageRestore(requested, 4, browserTime(25));

  assert.deepEqual(restored, {
    pendingPageNumber: 4,
    pageOneGuard: {
      restoredPageNumber: 4,
      expiresAtMs: 25 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
    },
  });
});

test("successful restore attempts for page one clear an existing guard", () => {
  const requested = requestPageRestore(5, browserTime(0));
  const restored = recordSuccessfulPageRestore(requested, 1, browserTime(25));

  assert.deepEqual(restored, {
    pendingPageNumber: 5,
    pageOneGuard: null,
  });
});

test("reported matching pending page accepts the page, clears pending, and arms the guard", () => {
  const requested = requestPageRestore(6, browserTime(0));
  const update = recordReportedPage(requested, 6, browserTime(40));

  assert.equal(update.acceptedPageNumber, 6);
  assert.equal(update.state.pendingPageNumber, null);
  assert.deepEqual(update.state.pageOneGuard, {
    restoredPageNumber: 6,
    expiresAtMs: 40 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  });
});

test("reported stale page asks the caller to retry a pending restore", () => {
  const requested = requestPageRestore(7, browserTime(0));

  assert.equal(pendingPageRestoreTarget(requested), 7);
  assert.equal(shouldRetryPendingPageRestore(requested, 1), true);
  assert.equal(shouldRetryPendingPageRestore(requested, 7), false);
});

test("recording a mismatched pending page leaves the pending target untouched", () => {
  const requested = requestPageRestore(7, browserTime(0));
  const update = recordReportedPage(requested, 1, browserTime(10));

  assert.equal(update.acceptedPageNumber, null);
  assert.equal(update.state, requested);
});

test("page-one guard ignores the first page-one report before expiry", () => {
  const state = recordSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );
  const update = recordReportedPage(state, 1, browserTime(999));

  assert.equal(update.acceptedPageNumber, null);
  assert.deepEqual(update.state, {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
});

test("page-one guard accepts non-page-one reports and clears the guard", () => {
  const state = recordSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );
  const update = recordReportedPage(state, 2, browserTime(500));

  assert.equal(update.acceptedPageNumber, 2);
  assert.deepEqual(update.state, {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
});

test("expired page-one guard accepts page one and clears the guard", () => {
  const state = recordSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );
  const update = recordReportedPage(
    state,
    1,
    browserTime(PAGE_RESTORE_STALE_EVENT_WINDOW_MS),
  );

  assert.equal(update.acceptedPageNumber, 1);
  assert.deepEqual(update.state, {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
});

test("page restore seed prioritizes pending target, then active guard, then no restore state", () => {
  const pending = requestPageRestore(8, browserTime(0));
  assert.deepEqual(pageRestoreSeed(pending, 500), {
    pageNumber: 8,
    shouldAttemptPendingRestore: true,
    state: pending,
  });

  const guarded = recordSuccessfulPageRestore(
    createPageRestoreState(),
    4,
    browserTime(0),
  );
  assert.deepEqual(pageRestoreSeed(guarded, 500), {
    pageNumber: 4,
    shouldAttemptPendingRestore: false,
    state: guarded,
  });

  assert.deepEqual(pageRestoreSeed(guarded, PAGE_RESTORE_STALE_EVENT_WINDOW_MS), {
    pageNumber: null,
    shouldAttemptPendingRestore: false,
    state: {
      pendingPageNumber: null,
      pageOneGuard: null,
    },
  });
});

test("expired guard cleanup and timeout guard clearing do not clear newer guards", () => {
  const older = recordSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );
  const olderGuard = older.pageOneGuard;
  assert.ok(olderGuard);

  const newer = recordSuccessfulPageRestore(older, 5, browserTime(200));
  assert.equal(clearExpiredPageOneGuard(older, 999), older);
  assert.deepEqual(clearExpiredPageOneGuard(older, 1000), {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
  assert.equal(clearPageOneGuardIfCurrent(newer, olderGuard), newer);
  assert.deepEqual(clearPageOneGuardIfCurrent(older, olderGuard), {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
});
