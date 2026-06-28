export const PAGE_RESTORE_STALE_EVENT_WINDOW_MS = 1000;

export type PageOneRestoreGuard = {
  restoredPageNumber: number;
  expiresAtMs: number;
};

export type PageRestoreState = {
  pendingPageNumber: number | null;
  pageOneGuard: PageOneRestoreGuard | null;
};

export type PageRestoreTimingOptions = {
  nowMs: number;
  armPageOneGuard: boolean;
};

export type ReportedPageUpdate = {
  acceptedPageNumber: number | null;
  state: PageRestoreState;
};

export type PageRestoreSeed = {
  pageNumber: number | null;
  shouldAttemptPendingRestore: boolean;
  state: PageRestoreState;
};

export function createPageRestoreState(): PageRestoreState {
  return {
    pendingPageNumber: null,
    pageOneGuard: null,
  };
}

function pageOneGuardForRestoredPage(
  pageNumber: number,
  { armPageOneGuard, nowMs }: PageRestoreTimingOptions,
): PageOneRestoreGuard | null {
  if (!armPageOneGuard || pageNumber <= 1) {
    return null;
  }
  return {
    restoredPageNumber: pageNumber,
    expiresAtMs: nowMs + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  };
}

export function requestPageRestore(
  pageNumber: number,
  options: PageRestoreTimingOptions,
): PageRestoreState {
  return {
    pendingPageNumber: pageNumber,
    pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
  };
}

export function recordSuccessfulPageRestore(
  state: PageRestoreState,
  pageNumber: number,
  options: PageRestoreTimingOptions,
): PageRestoreState {
  return {
    ...state,
    pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
  };
}

export function clearExpiredPageOneGuard(
  state: PageRestoreState,
  nowMs: number,
): PageRestoreState {
  const guard = state.pageOneGuard;
  if (!guard || nowMs < guard.expiresAtMs) {
    return state;
  }
  return {
    ...state,
    pageOneGuard: null,
  };
}

function pageOneGuardsEqual(
  left: PageOneRestoreGuard | null,
  right: PageOneRestoreGuard | null,
): boolean {
  if (!left || !right) {
    return left === right;
  }
  return (
    left.restoredPageNumber === right.restoredPageNumber &&
    left.expiresAtMs === right.expiresAtMs
  );
}

export function clearPageOneGuardIfCurrent(
  state: PageRestoreState,
  guard: PageOneRestoreGuard,
): PageRestoreState {
  if (!pageOneGuardsEqual(state.pageOneGuard, guard)) {
    return state;
  }
  return {
    ...state,
    pageOneGuard: null,
  };
}

export function pendingPageRestoreTarget(
  state: PageRestoreState,
): number | null {
  return state.pendingPageNumber;
}

export function shouldRetryPendingPageRestore(
  state: PageRestoreState,
  pageNumber: number,
): boolean {
  const pendingPageNumber = state.pendingPageNumber;
  return pendingPageNumber !== null && pageNumber !== pendingPageNumber;
}

export function recordReportedPage(
  state: PageRestoreState,
  pageNumber: number,
  options: PageRestoreTimingOptions,
): ReportedPageUpdate {
  const pendingPageNumber = state.pendingPageNumber;
  if (pendingPageNumber !== null) {
    if (pageNumber === pendingPageNumber) {
      return {
        acceptedPageNumber: pageNumber,
        state: {
          pendingPageNumber: null,
          pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
        },
      };
    }
    return {
      acceptedPageNumber: null,
      state,
    };
  }

  const stateWithFreshGuard = clearExpiredPageOneGuard(state, options.nowMs);
  const guard = stateWithFreshGuard.pageOneGuard;
  if (!guard) {
    return {
      acceptedPageNumber: pageNumber,
      state: stateWithFreshGuard,
    };
  }

  const nextState = {
    ...stateWithFreshGuard,
    pageOneGuard: null,
  };
  if (pageNumber === 1 && guard.restoredPageNumber > 1) {
    return {
      acceptedPageNumber: null,
      state: nextState,
    };
  }

  return {
    acceptedPageNumber: pageNumber,
    state: nextState,
  };
}

export function pageRestoreSeed(
  state: PageRestoreState,
  nowMs: number,
): PageRestoreSeed {
  if (state.pendingPageNumber !== null) {
    return {
      pageNumber: state.pendingPageNumber,
      shouldAttemptPendingRestore: true,
      state,
    };
  }

  const stateWithFreshGuard = clearExpiredPageOneGuard(state, nowMs);
  const guard = stateWithFreshGuard.pageOneGuard;
  if (guard) {
    return {
      pageNumber: guard.restoredPageNumber,
      shouldAttemptPendingRestore: false,
      state: stateWithFreshGuard,
    };
  }

  return {
    pageNumber: null,
    shouldAttemptPendingRestore: false,
    state: stateWithFreshGuard,
  };
}
