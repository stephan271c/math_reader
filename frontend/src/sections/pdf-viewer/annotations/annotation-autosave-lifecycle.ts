export interface AnnotationAutosaveAttempt {
  apiUrl: string;
  backendDocumentId: string;
  controller: AbortController;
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

export function cleanAnnotationAutosaveDocumentState(): AnnotationAutosaveDocumentState {
  return { phase: "clean" };
}

export function annotationAutosaveDocumentIsTracked(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase !== "clean";
}

export function annotationAutosaveDebounceTimer(
  state: AnnotationAutosaveDocumentState,
): number | null {
  return state.phase === "debouncing" ? state.timer : null;
}

export function annotationAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveAttempt | null {
  return state.phase === "saving" ? state.attempt : null;
}

export function annotationAutosaveAttemptIsCurrent(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
): state is SavingAnnotationAutosaveState {
  return state.phase === "saving" && state.attempt === attempt;
}

export function annotationAutosaveIsSaving(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase === "saving";
}

export function annotationAutosaveShouldSchedule(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return state.phase === "dirty" || state.phase === "retryable-dirty";
}

export function annotationAutosaveCanStart(
  state: AnnotationAutosaveDocumentState,
): boolean {
  return annotationAutosaveShouldSchedule(state);
}

export function markAnnotationAutosaveDirty(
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

export function markAnnotationAutosaveDebouncing(
  state: AnnotationAutosaveDocumentState,
  timer: number,
): AnnotationAutosaveDocumentState {
  if (!annotationAutosaveShouldSchedule(state)) {
    return state;
  }
  return {
    phase: "debouncing",
    timer,
  };
}

export function clearAnnotationAutosaveDebounce(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveDocumentState {
  if (state.phase !== "debouncing") {
    return state;
  }
  return { phase: "dirty" };
}

export function consumeAnnotationAutosaveDebounce(
  state: AnnotationAutosaveDocumentState,
): AnnotationAutosaveDocumentState {
  return clearAnnotationAutosaveDebounce(state);
}

export function startAnnotationAutosaveAttempt(
  state: AnnotationAutosaveDocumentState,
  attempt: AnnotationAutosaveAttempt,
): AnnotationAutosaveDocumentState {
  if (!annotationAutosaveCanStart(state)) {
    return state;
  }
  return {
    attempt,
    phase: "saving",
    retryAfterSave: false,
  };
}

export function completeAnnotationAutosaveAttempt(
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
  if (!annotationAutosaveAttemptIsCurrent(state, attempt)) {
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
  return cleanAnnotationAutosaveDocumentState();
}
