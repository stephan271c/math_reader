import assert from "node:assert/strict";
import test from "node:test";

import { ChatDraftStore } from "@/lib/chat/drafts";
import type { PdfChatMessage } from "@/lib/chat/types";

const sourceMessageId = "11111111-1111-4111-8111-111111111111";
const quote = {
  source_message_id: sourceMessageId,
  selected_text: "Second occurrence 😀",
  locator: { body_index: 2, start: 41, end: 61 },
};

test("mixed artifact and chat drafts preserve source snapshots through rejection and admission", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("artifacts", null);
  const artifact = store.addAnnotation(scope, {
    source_role: "artifact",
    source_artifact_id: "aaaaaaaa-aaaa-4aaa-8aaa-000000000001",
    source_filename: "notes.md",
    source_updated_at: "2026-09-11T12:00:00Z",
    selected_text: "A rendered quotation 🧮",
    locator: { body_index: 0, start: 10, end: 33 },
  })!;
  const chat = store.addAnnotation(scope, quote)!;
  store.updateCommentBuffer(scope, artifact.id, "Explain the note");
  store.saveComment(scope, artifact.id);
  store.promote(scope, "created-thread");
  const captured = store.capture(scope, "attempt", "", []);
  assert.deepEqual(
    captured.map((entry) => entry.source_role),
    ["artifact", "assistant"],
  );
  assert.equal("source_message_id" in captured[0]!, false);
  assert.equal("commentBuffer" in captured[0]!, false);
  assert.equal(
    store.getSnapshot(store.scope("another-project", "created-thread"))
      .annotations.length,
    0,
  );
  store.settle(scope, "attempt", "rejected");
  assert.deepEqual(store.capture(scope, "retry", "", []), captured);
  store.reconcileHistory(scope, [
    {
      id: "accepted-human",
      role: "user",
      parts: [{ type: "text", text: "" }],
      metadata: { chat_annotations: [...captured] },
    },
  ]);
  assert.equal(store.getSnapshot(scope).annotations.length, 0);
  assert.ok(chat);
});

test("reopening requires confirmation and clearing an existing comment cannot resurrect it", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("comments", "thread");
  const entry = store.addAnnotation(scope, quote)!;
  assert.equal(store.getSnapshot(scope).annotations[0]?.commentBuffer, "");
  assert.equal(store.dismissEmptyComment(scope, entry.id), true);
  store.beginComment(scope, entry.id);
  store.updateCommentBuffer(
    scope,
    entry.id,
    "Explain this quotation\nin detail.",
  );
  assert.equal(store.dismissEmptyComment(scope, entry.id), false);
  assert.throws(() => store.capture(scope, "submit", "", []), /Save the open/);
  store.saveComment(scope, entry.id);
  assert.equal(
    store.getSnapshot(scope).annotations[0]?.comment,
    "Explain this quotation\nin detail.",
  );
  store.beginComment(scope, entry.id);
  assert.throws(() => store.capture(scope, "submit", "", []), /Save the open/);
  store.updateCommentBuffer(scope, entry.id, "");
  store.dismissEmptyComment(scope, entry.id);
  const captured = store.capture(scope, "submit", "", []);
  assert.equal(captured[0]?.comment, null);
  assert.equal("commentBuffer" in captured[0]!, false);
});

test("annotation capture excludes ephemeral selection geometry from draft and transport snapshots", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("geometry", "thread");
  const selectionAction = {
    ...quote,
    top: 85,
    left: 92,
    locator: { ...quote.locator, pixelTop: 120 },
  };
  const entry = store.addAnnotation(scope, selectionAction)!;
  assert.equal("top" in entry, false);
  assert.equal("left" in entry, false);
  assert.equal("pixelTop" in entry.locator, false);
  const captured = store.capture(scope, "submission", "", []);
  assert.deepEqual(captured, [
    {
      id: entry.id,
      source_message_id: quote.source_message_id,
      source_role: "assistant",
      selected_text: quote.selected_text,
      locator: quote.locator,
    },
  ]);
});

test("capture locks only its entries; admission preserves later quotes and newer prompt text", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("admission", "thread");
  const first = store.addAnnotation(scope, quote)!;
  store.updateCommentBuffer(scope, first.id, "Saved");
  store.saveComment(scope, first.id);
  store.setPrompt(scope, "Original prompt");
  store.capture(scope, "submit", "Original prompt", []);
  assert.equal(store.removeAnnotation(scope, first.id), false);
  assert.equal(store.updateCommentBuffer(scope, first.id, "Changed"), false);
  const later = store.addAnnotation(scope, {
    ...quote,
    selected_text: "Later quotation",
  })!;
  store.setPrompt(scope, "Later typing");
  store.settle(scope, "wrong-submit", "admitted");
  assert.equal(store.getSnapshot(scope).annotations.length, 2);
  store.settle(scope, "submit", "admitted");
  const draft = store.getSnapshot(scope);
  assert.equal(draft.prompt, "Later typing");
  assert.deepEqual(
    draft.annotations.map((entry) => entry.id),
    [later.id],
  );
  assert.deepEqual(draft.pendingSubmissions, []);
});

test("rejection unlocks quotes and restores only an unchanged captured prompt revision", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("rejection", "thread");
  const entry = store.addAnnotation(scope, quote)!;
  store.setPrompt(scope, "Retry me");
  store.capture(scope, "first", "Retry me", []);
  store.settle(scope, "first", "rejected");
  assert.equal(store.getSnapshot(scope).prompt, "Retry me");
  assert.equal(store.beginComment(scope, entry.id), true);
  store.dismissEmptyComment(scope, entry.id);
  store.capture(scope, "second", "Retry me", []);
  store.setPrompt(scope, "New typing");
  store.setPrompt(scope, "");
  store.settle(scope, "second", "retired");
  assert.equal(store.getSnapshot(scope).prompt, "");
  assert.equal(
    store.getSnapshot(scope).annotations[0]?.submissionId,
    undefined,
  );
});

test("reload restores local identity and unchecked buffers; promotion moves their scope", () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const persisted = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => persisted.get(key) ?? null,
      setItem: (key: string, value: string) => persisted.set(key, value),
    },
  });
  try {
    const before = new ChatDraftStore();
    const local = before.bindRuntime("project", "runtime-local", null);
    before.setPrompt(local, "Persist this next question");
    const entry = before.addAnnotation(local, quote)!;
    before.updateCommentBuffer(local, entry.id, "Not yet checked");
    const creation = before.prepareCreation(local, {
      creationToken: "stable-creation-token",
      title: "Original creation title",
      workspaceState: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
      },
    });
    // A prior buggy client saved viewport placement next to the quote. Loading
    // the durable draft must discard those non-contract fields before retry.
    for (const [storageKey, raw] of persisted) {
      persisted.set(
        storageKey,
        raw.replace('"selected_text":', '"top":90,"left":80,"selected_text":'),
      );
    }
    const restored = new ChatDraftStore();
    const restoredScope = restored.scope("project", null);
    assert.deepEqual(restoredScope, local);
    assert.equal(
      restored.getSnapshot(restoredScope).annotations[0]?.commentBuffer,
      "Not yet checked",
    );
    assert.equal(
      "top" in restored.getSnapshot(restoredScope).annotations[0]!,
      false,
    );
    assert.equal(
      "left" in restored.getSnapshot(restoredScope).annotations[0]!,
      false,
    );
    assert.deepEqual(
      restored.prepareCreation(restoredScope, {
        ...creation,
        creationToken: "a-different-attempt",
        title: "Changed after reload",
      }),
      creation,
    );
    restored.promote(restoredScope, "canonical-thread");
    assert.equal(
      restored.getSnapshot(restoredScope).prompt,
      "Persist this next question",
    );
    const afterReload = new ChatDraftStore();
    assert.equal(
      afterReload.getSnapshot(afterReload.scope("project", "canonical-thread"))
        .annotations[0]?.commentBuffer,
      "Not yet checked",
    );
    assert.equal(
      afterReload.getSnapshot(
        afterReload.scope("other-project", "canonical-thread"),
      ).annotations.length,
      0,
    );
    assert.notDeepEqual(afterReload.scope("project", null), local);
    afterReload.deleteProject("project");
    const afterDelete = new ChatDraftStore();
    assert.equal(
      afterDelete.getSnapshot(afterDelete.scope("project", "canonical-thread"))
        .prompt,
      "",
    );
  } finally {
    if (previous) Object.defineProperty(globalThis, "localStorage", previous);
    else Reflect.deleteProperty(globalThis, "localStorage");
  }
});

test("canonical reconciliation retires accepted snapshots and rejects only unadmitted ownership", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("reconcile", "thread");
  const old: PdfChatMessage = {
    id: "old-human",
    role: "user",
    parts: [{ type: "text", text: "Same prompt" }],
  };
  store.observeHistory(scope, [old]);
  store.setPrompt(scope, "Same prompt");
  store.capture(scope, "rejected", "Same prompt", []);
  assert.deepEqual(store.reconcileHistory(scope, [old]), []);
  assert.deepEqual(
    store.reconcileHistory(scope, [old], { rejectUnmatched: true }),
    [{ submissionId: "rejected", outcome: "rejected" }],
  );
  const entry = store.addAnnotation(scope, quote)!;
  const annotations = store.capture(scope, "accepted", "Same prompt", []);
  const human: PdfChatMessage = {
    id: "new-human",
    role: "user",
    parts: [{ type: "text", text: "Same prompt" }],
    metadata: { chat_annotations: [...annotations] },
  };
  assert.deepEqual(store.reconcileHistory(scope, [old, human]), [
    { submissionId: "accepted", outcome: "admitted" },
  ]);
  assert.equal(
    store.getSnapshot(scope).annotations.some((item) => item.id === entry.id),
    false,
  );
  assert.equal(store.getSnapshot(scope).prompt, "");
});

test("a second local runtime has a separate draft while the first initializes", () => {
  const store = new ChatDraftStore();
  const first = store.bindRuntime("project", "initializing-runtime", null);
  store.setPrompt(first, "First prompt");
  const second = store.bindRuntime("project", "new-runtime", null);
  assert.notEqual(second.draftId, first.draftId);
  store.setPrompt(second, "Second prompt");
  store.promote(first, "canonical-first");
  assert.equal(store.getSnapshot(first).prompt, "First prompt");
  assert.equal(store.getSnapshot(second).prompt, "Second prompt");
  assert.equal(store.scope("project", null).draftId, second.draftId);
});

test("quote and comment limits count code points, and deletion preserves stable IDs and order", () => {
  const store = new ChatDraftStore();
  const scope = store.scope("bounds", "thread");
  const one = store.addAnnotation(scope, {
    ...quote,
    selected_text: "😀".repeat(50_000),
  })!;
  assert.ok(one);
  assert.equal(
    store.addAnnotation(scope, {
      ...quote,
      selected_text: "😀".repeat(50_001),
    }),
    null,
  );
  assert.equal(
    store.updateCommentBuffer(scope, one.id, "😀".repeat(20_000)),
    true,
  );
  assert.equal(
    store.updateCommentBuffer(scope, one.id, "😀".repeat(20_001)),
    false,
  );
  const two = store.addAnnotation(scope, quote)!;
  const three = store.addAnnotation(scope, quote)!;
  store.removeAnnotation(scope, two.id);
  assert.deepEqual(
    store.getSnapshot(scope).annotations.map((entry) => entry.id),
    [one.id, three.id],
  );
  for (let index = 2; index < 32; index++)
    assert.ok(store.addAnnotation(scope, quote));
  assert.equal(store.addAnnotation(scope, quote), null);
});
