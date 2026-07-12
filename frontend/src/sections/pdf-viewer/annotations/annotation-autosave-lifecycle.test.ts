import assert from "node:assert/strict";
import { test } from "node:test";

import {
  annotationAutosaveAttemptIsCurrent,
  annotationAutosaveDebounceTimer,
  annotationAutosaveIsSaving,
  annotationAutosaveShouldSchedule,
  cleanAnnotationAutosaveDocumentState,
  completeAnnotationAutosaveAttempt,
  clearAnnotationAutosaveDebounce,
  markAnnotationAutosaveDebouncing,
  markAnnotationAutosaveDirty,
  retireAnnotationAutosaveAttempt,
  startAnnotationAutosaveAttempt,
  type AnnotationAutosaveAttempt,
} from "./annotation-autosave-lifecycle";

function autosaveAttempt(
  backendDocumentId = "backend-doc-1",
): AnnotationAutosaveAttempt {
  return {
    apiUrl: "http://api.test",
    backendDocumentId,
    controller: new AbortController(),
  };
}

test("autosave lifecycle replays edits captured during a successful save", () => {
  let state = markAnnotationAutosaveDirty(
    cleanAnnotationAutosaveDocumentState(),
  );
  state = markAnnotationAutosaveDebouncing(state, 12);
  assert.equal(annotationAutosaveDebounceTimer(state), 12);
  state = clearAnnotationAutosaveDebounce(state);

  const attempt = autosaveAttempt();
  state = startAnnotationAutosaveAttempt(state, attempt);
  assert.equal(annotationAutosaveAttemptIsCurrent(state, attempt), true);
  state = markAnnotationAutosaveDirty(state);
  assert.equal(annotationAutosaveIsSaving(state), true);

  state = completeAnnotationAutosaveAttempt(state, attempt, {
    canceledOrStale: false,
    savedCurrentAttempt: true,
  });

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(annotationAutosaveShouldSchedule(state), true);
});

test("autosave lifecycle keeps ordinary failures visible until a later edit", () => {
  const attempt = autosaveAttempt();
  let state = startAnnotationAutosaveAttempt(
    markAnnotationAutosaveDirty(cleanAnnotationAutosaveDocumentState()),
    attempt,
  );

  state = completeAnnotationAutosaveAttempt(state, attempt, {
    canceledOrStale: false,
    savedCurrentAttempt: false,
  });

  assert.equal(state.phase, "failed");
  assert.equal(annotationAutosaveShouldSchedule(state), false);

  state = markAnnotationAutosaveDirty(state);
  assert.equal(state.phase, "dirty");
  assert.equal(annotationAutosaveShouldSchedule(state), true);
});

test("autosave lifecycle makes stale or cancelled attempts retryable", () => {
  const attempt = autosaveAttempt();
  let state = startAnnotationAutosaveAttempt(
    markAnnotationAutosaveDirty(cleanAnnotationAutosaveDocumentState()),
    attempt,
  );

  state = completeAnnotationAutosaveAttempt(state, attempt, {
    canceledOrStale: true,
    savedCurrentAttempt: false,
  });

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(annotationAutosaveShouldSchedule(state), true);
});

test("autosave lifecycle ignores invalid starts and stale completions", () => {
  const firstAttempt = autosaveAttempt("backend-doc-1");
  const staleAttempt = autosaveAttempt("backend-doc-2");
  let state = cleanAnnotationAutosaveDocumentState();

  const cleanState = state;
  state = startAnnotationAutosaveAttempt(state, firstAttempt);
  assert.equal(state, cleanState);
  assert.equal(annotationAutosaveAttemptIsCurrent(state, firstAttempt), false);

  state = markAnnotationAutosaveDirty(state);
  state = startAnnotationAutosaveAttempt(state, firstAttempt);
  assert.equal(annotationAutosaveAttemptIsCurrent(state, firstAttempt), true);

  const savingState = state;
  state = completeAnnotationAutosaveAttempt(state, staleAttempt, {
    canceledOrStale: false,
    savedCurrentAttempt: true,
  });

  assert.equal(state, savingState);
  assert.equal(annotationAutosaveIsSaving(state), true);
  assert.equal(annotationAutosaveAttemptIsCurrent(state, firstAttempt), true);
});

test("autosave lifecycle retires exact attempt ownership into retryable work", () => {
  const attempt = autosaveAttempt();
  let state = startAnnotationAutosaveAttempt(
    markAnnotationAutosaveDirty(cleanAnnotationAutosaveDocumentState()),
    attempt,
  );

  state = retireAnnotationAutosaveAttempt(state, attempt);

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(annotationAutosaveAttemptIsCurrent(state, attempt), false);
  assert.equal(annotationAutosaveShouldSchedule(state), true);
});
