import assert from "node:assert/strict";
import { test } from "node:test";

import {
  isCurrentAutosaveAttempt,
  autosaveDebounceTimer,
  isAutosaveSaving,
  shouldScheduleAutosave,
  cleanAutosaveState,
  completeAutosaveAttempt,
  clearAutosaveDebounce,
  markAutosaveDebouncing,
  markAutosaveDirty,
  retireAutosaveAttempt,
  startAutosaveAttempt,
  type AnnotationAutosaveAttempt,
} from "./annotation-autosave-lifecycle";

function autosaveAttempt(
  backendDocumentId = "backend-doc-1",
): AnnotationAutosaveAttempt {
  return {
    backendDocumentId,
    controller: new AbortController(),
    transportApiUrl: "http://api.test",
  };
}

test("autosave lifecycle replays edits captured during a successful save", () => {
  let state = markAutosaveDirty(cleanAutosaveState());
  state = markAutosaveDebouncing(state, 12);
  assert.equal(autosaveDebounceTimer(state), 12);
  state = clearAutosaveDebounce(state);

  const attempt = autosaveAttempt();
  state = startAutosaveAttempt(state, attempt);
  assert.equal(isCurrentAutosaveAttempt(state, attempt), true);
  state = markAutosaveDirty(state);
  assert.equal(isAutosaveSaving(state), true);

  state = completeAutosaveAttempt(state, attempt, {
    canceledOrStale: false,
    savedCurrentAttempt: true,
  });

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(shouldScheduleAutosave(state), true);
});

test("autosave lifecycle keeps ordinary failures visible until a later edit", () => {
  const attempt = autosaveAttempt();
  let state = startAutosaveAttempt(
    markAutosaveDirty(cleanAutosaveState()),
    attempt,
  );

  state = completeAutosaveAttempt(state, attempt, {
    canceledOrStale: false,
    savedCurrentAttempt: false,
  });

  assert.equal(state.phase, "failed");
  assert.equal(shouldScheduleAutosave(state), false);

  state = markAutosaveDirty(state);
  assert.equal(state.phase, "dirty");
  assert.equal(shouldScheduleAutosave(state), true);
});

test("autosave lifecycle makes stale or cancelled attempts retryable", () => {
  const attempt = autosaveAttempt();
  let state = startAutosaveAttempt(
    markAutosaveDirty(cleanAutosaveState()),
    attempt,
  );

  state = completeAutosaveAttempt(state, attempt, {
    canceledOrStale: true,
    savedCurrentAttempt: false,
  });

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(shouldScheduleAutosave(state), true);
});

test("autosave lifecycle ignores invalid starts and stale completions", () => {
  const firstAttempt = autosaveAttempt("backend-doc-1");
  const staleAttempt = autosaveAttempt("backend-doc-2");
  let state = cleanAutosaveState();

  const cleanState = state;
  state = startAutosaveAttempt(state, firstAttempt);
  assert.equal(state, cleanState);
  assert.equal(isCurrentAutosaveAttempt(state, firstAttempt), false);

  state = markAutosaveDirty(state);
  state = startAutosaveAttempt(state, firstAttempt);
  assert.equal(isCurrentAutosaveAttempt(state, firstAttempt), true);

  const savingState = state;
  state = completeAutosaveAttempt(state, staleAttempt, {
    canceledOrStale: false,
    savedCurrentAttempt: true,
  });

  assert.equal(state, savingState);
  assert.equal(isAutosaveSaving(state), true);
  assert.equal(isCurrentAutosaveAttempt(state, firstAttempt), true);
});

test("autosave lifecycle retires exact attempt ownership into retryable work", () => {
  const attempt = autosaveAttempt();
  let state = startAutosaveAttempt(
    markAutosaveDirty(cleanAutosaveState()),
    attempt,
  );

  state = retireAutosaveAttempt(state, attempt);

  assert.equal(state.phase, "retryable-dirty");
  assert.equal(isCurrentAutosaveAttempt(state, attempt), false);
  assert.equal(shouldScheduleAutosave(state), true);
});
