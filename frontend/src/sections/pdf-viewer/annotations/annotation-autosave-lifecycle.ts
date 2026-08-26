export interface AnnotationAutosaveAttempt {
  backendDocumentId: string;
  controller: AbortController;
  transportApiUrl: string;
}

interface CleanAnnotationAutosaveState {
  phase: "clean";
}

interface DirtyAnnotationAutosaveState {
  phase: "dirty";
}

interface DebouncingAnnotationAutosaveState {
  phase: "debouncing";
  timer: number;
}

interface SavingAnnotationAutosaveState {
  attempt: AnnotationAutosaveAttempt;
  phase: "saving";
  retryAfterSave: boolean;
}

interface RetryableDirtyAnnotationAutosaveState {
  phase: "retryable-dirty";
}

interface FailedAnnotationAutosaveState {
  phase: "failed";
}

export type AnnotationAutosaveDocumentState =
  | CleanAnnotationAutosaveState
  | DirtyAnnotationAutosaveState
  | DebouncingAnnotationAutosaveState
  | SavingAnnotationAutosaveState
  | RetryableDirtyAnnotationAutosaveState
  | FailedAnnotationAutosaveState;

export function cleanAutosaveState(): AnnotationAutosaveDocumentState {
  return { phase: "clean" };
}

export function isAutosaveStateTracked(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase !== "clean";
}

export function autosaveDebounceTimer(
  state: AnnotationAutosaveDocumentState,
): number | null {
  return state.phase === "debouncing" ? state.timer : null;
}

export function autosaveAttempt(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveAttempt | null {
  return state.phase === "saving" ? state.attempt : null;
}

export function isCurrentAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
): state is SavingAnnotationAutosaveState {
  return state.phase === "saving" && state.attempt === attempt;
}

export function isAutosaveSaving(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase === "saving";
}

export function shouldScheduleAutosave(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase === "dirty" || state.phase === "retryable-dirty";
}

export function markAutosaveDirty(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveDocumentState {
  if (state.phase === "saving") {
    return {
      ...state,
      retryAfterSave: true,
    };
  }
  return { phase: "dirty" };
}

export function markAutosaveDebouncing(
  state: AnnotationAutosaveDocumentState,
  timer: number,
): AnnotationAutosaveDocumentState {
  if (!shouldScheduleAutosave(state)) {
    return state;
  }
  return {
    phase: "debouncing",
    timer,
  };
}

export function clearAutosaveDebounce(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveDocumentState {
  if (state.phase !== "debouncing") {
    return state;
  }
  return { phase: "dirty" };
}

export function startAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
): AnnotationAutosaveDocumentState {
  if (!shouldScheduleAutosave(state)) {
    return state;
  }
  return {
    attempt,
    phase: "saving",
    retryAfterSave: false,
  };
}

export function completeAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
  {
    canceledOrStale,
    savedCurrentAttempt,
  }: {
    canceledOrStale: boolean;
    savedCurrentAttempt: boolean;
  },
): AnnotationAutosaveDocumentState {
  if (!isCurrentAutosaveAttempt(state, attempt)) {
    return state;
  }

  if (state.retryAfterSave) {
    return { phase: "retryable-dirty" };
  }
  if (!savedCurrentAttempt && canceledOrStale) {
    return { phase: "retryable-dirty" };
  }
  if (!savedCurrentAttempt) {
    return { phase: "failed" };
  }
  return cleanAutosaveState();
}

export function retireAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
): AnnotationAutosaveDocumentState {
  if (!isCurrentAutosaveAttempt(state, attempt)) {
    return state;
  }
  return { phase: "retryable-dirty" };
}
