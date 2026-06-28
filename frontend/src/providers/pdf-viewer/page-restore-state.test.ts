import assert from "node:assert/strict";
import test from "node:test";

import {
  PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  clearExpiredStalePageOneGuard,
  clearPageOneGuardIfCurrent,
  createPageRestoreState,
  pageRestoreStateAfterReportedPage,
  pendingPageRestoreTarget,
  rememberPageRestoreTarget,
  rememberSuccessfulPageRestore,
  restoredPageGuardTarget,
  shouldRetryPageRestoreAfterReport,
  shouldStoreReportedPage,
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

test("page restore remembers a pending target and guards restored pages after page one", () => {
  const state = rememberPageRestoreTarget(3, browserTime(10));

  assert.equal(pendingPageRestoreTarget(state), 3);
  assert.deepEqual(state.pageOneGuard, {
    restoredPageNumber: 3,
    expiresAtMs: 10 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  });
});

test("page one and non-browser restores do not arm the stale page-one guard", () => {
  assert.deepEqual(rememberPageRestoreTarget(1, browserTime(10)), {
    pendingPageNumber: 1,
    pageOneGuard: null,
  });
  assert.deepEqual(rememberPageRestoreTarget(3, serverTime(10)), {
    pendingPageNumber: 3,
    pageOneGuard: null,
  });
});

test("successful restore attempts replace the stale page-one guard", () => {
  const requested = rememberPageRestoreTarget(4, browserTime(0));
  const restored = rememberSuccessfulPageRestore(requested, 4, browserTime(25));

  assert.deepEqual(restored, {
    pendingPageNumber: null,
    pageOneGuard: {
      restoredPageNumber: 4,
      expiresAtMs: 25 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
    },
  });
});

test("matching pending page reports are stored and clear the pending target", () => {
  const requested = rememberPageRestoreTarget(6, browserTime(0));

  assert.equal(shouldStoreReportedPage(requested, 6, 40), true);
  assert.deepEqual(
    pageRestoreStateAfterReportedPage(requested, 6, browserTime(40)),
    {
      pendingPageNumber: null,
      pageOneGuard: {
        restoredPageNumber: 6,
        expiresAtMs: 40 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
      },
    },
  );
});

test("mismatched pending reports retry restore and leave pending target untouched", () => {
  const requested = rememberPageRestoreTarget(7, browserTime(0));

  assert.equal(shouldRetryPageRestoreAfterReport(requested, 1), true);
  assert.equal(shouldRetryPageRestoreAfterReport(requested, 7), false);
  assert.equal(shouldStoreReportedPage(requested, 1, 10), false);
  assert.equal(shouldStoreReportedPage(requested, 2, 10), false);
  assert.equal(
    pageRestoreStateAfterReportedPage(requested, 1, browserTime(10)),
    requested,
  );
  assert.equal(
    pageRestoreStateAfterReportedPage(requested, 2, browserTime(10)),
    requested,
  );
});

test("matching reports after a pending restore are accepted as completed restores", () => {
  const requested = rememberPageRestoreTarget(7, browserTime(0));

  assert.equal(shouldRetryPageRestoreAfterReport(requested, 7), false);
  assert.equal(shouldStoreReportedPage(requested, 7, 10), true);
  assert.deepEqual(
    pageRestoreStateAfterReportedPage(requested, 7, browserTime(10)),
    {
      pendingPageNumber: null,
      pageOneGuard: {
        restoredPageNumber: 7,
        expiresAtMs: 10 + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
      },
    },
  );
});

test("stale immediate page-one reports after non-page-one restore are ignored until the guard expires", () => {
  const state = rememberSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );

  assert.equal(shouldStoreReportedPage(state, 1, 999), false);
  const afterFirstStaleReport = pageRestoreStateAfterReportedPage(
    state,
    1,
    browserTime(999),
  );
  assert.deepEqual(afterFirstStaleReport, state);

  assert.equal(shouldStoreReportedPage(afterFirstStaleReport, 1, 999), false);
  assert.deepEqual(
    pageRestoreStateAfterReportedPage(
      afterFirstStaleReport,
      1,
      browserTime(999),
    ),
    state,
  );
});

test("normal reports after a restore are stored and clear the stale guard", () => {
  const state = rememberSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );

  assert.equal(shouldStoreReportedPage(state, 2, 500), true);
  assert.deepEqual(
    pageRestoreStateAfterReportedPage(state, 2, browserTime(500)),
    {
      pendingPageNumber: null,
      pageOneGuard: null,
    },
  );
});

test("expired stale page-one guard accepts page one and clears the guard", () => {
  const state = rememberSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );

  assert.equal(
    shouldStoreReportedPage(state, 1, PAGE_RESTORE_STALE_EVENT_WINDOW_MS),
    true,
  );
  assert.deepEqual(
    pageRestoreStateAfterReportedPage(
      state,
      1,
      browserTime(PAGE_RESTORE_STALE_EVENT_WINDOW_MS),
    ),
    {
      pendingPageNumber: null,
      pageOneGuard: null,
    },
  );
});

test("seeding current page uses pending target first, then active restore guard", () => {
  const pending = rememberPageRestoreTarget(8, browserTime(0));
  assert.equal(pendingPageRestoreTarget(pending), 8);

  const guarded = rememberSuccessfulPageRestore(
    createPageRestoreState(),
    4,
    browserTime(0),
  );
  assert.deepEqual(restoredPageGuardTarget(guarded, 500), {
    pageNumber: 4,
    state: guarded,
  });
  assert.deepEqual(
    restoredPageGuardTarget(guarded, PAGE_RESTORE_STALE_EVENT_WINDOW_MS),
    {
      pageNumber: null,
      state: {
        pendingPageNumber: null,
        pageOneGuard: null,
      },
    },
  );
});

test("expired guard cleanup and timeout guard clearing do not clear newer guards", () => {
  const older = rememberSuccessfulPageRestore(
    createPageRestoreState(),
    3,
    browserTime(0),
  );
  const olderGuard = older.pageOneGuard;
  assert.ok(olderGuard);

  const newer = rememberSuccessfulPageRestore(older, 5, browserTime(200));
  assert.equal(clearExpiredStalePageOneGuard(older, 999), older);
  assert.deepEqual(clearExpiredStalePageOneGuard(older, 1000), {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
  assert.equal(clearPageOneGuardIfCurrent(newer, olderGuard), newer);
  assert.deepEqual(clearPageOneGuardIfCurrent(older, olderGuard), {
    pendingPageNumber: null,
    pageOneGuard: null,
  });
});
