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

export function rememberPageRestoreTarget(
  pageNumber: number,
  options: PageRestoreTimingOptions,
): PageRestoreState {
  return {
    pendingPageNumber: pageNumber,
    pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
  };
}

export function rememberSuccessfulPageRestore(
  state: PageRestoreState,
  pageNumber: number,
  options: PageRestoreTimingOptions,
): PageRestoreState {
  return {
    ...state,
    pendingPageNumber: null,
    pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
  };
}

export function clearExpiredStalePageOneGuard(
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

export function shouldRetryPageRestoreAfterReport(
  state: PageRestoreState,
  pageNumber: number,
): boolean {
  const pendingPageNumber = state.pendingPageNumber;
  return (
    pendingPageNumber !== null && pendingPageNumber > 1 && pageNumber === 1
  );
}

export function shouldStoreReportedPage(
  state: PageRestoreState,
  pageNumber: number,
  nowMs: number,
): boolean {
  const pendingPageNumber = state.pendingPageNumber;
  if (pendingPageNumber !== null) {
    return pendingPageNumber === pageNumber;
  }

  const stateWithFreshGuard = clearExpiredStalePageOneGuard(state, nowMs);
  const guard = stateWithFreshGuard.pageOneGuard;
  if (!guard) {
    return true;
  }

  return !(pageNumber === 1 && guard.restoredPageNumber > 1);
}

export function pageRestoreStateAfterReportedPage(
  state: PageRestoreState,
  pageNumber: number,
  options: PageRestoreTimingOptions,
): PageRestoreState {
  const pendingPageNumber = state.pendingPageNumber;
  if (pendingPageNumber !== null) {
    if (pendingPageNumber !== pageNumber) {
      return state;
    }
    return {
      pendingPageNumber: null,
      pageOneGuard: pageOneGuardForRestoredPage(pageNumber, options),
    };
  }

  const stateWithFreshGuard = clearExpiredStalePageOneGuard(
    state,
    options.nowMs,
  );
  if (!stateWithFreshGuard.pageOneGuard) {
    return stateWithFreshGuard;
  }
  if (
    pageNumber === 1 &&
    stateWithFreshGuard.pageOneGuard.restoredPageNumber > 1
  ) {
    return stateWithFreshGuard;
  }
  return {
    ...stateWithFreshGuard,
    pageOneGuard: null,
  };
}

export function restoredPageGuardTarget(
  state: PageRestoreState,
  nowMs: number,
): { pageNumber: number | null; state: PageRestoreState } {
  const stateWithFreshGuard = clearExpiredStalePageOneGuard(state, nowMs);
  const guard = stateWithFreshGuard.pageOneGuard;
  if (guard) {
    return {
      pageNumber: guard.restoredPageNumber,
      state: stateWithFreshGuard,
    };
  }

  return {
    pageNumber: null,
    state: stateWithFreshGuard,
  };
}
