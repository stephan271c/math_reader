import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, cleanup, render } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  MAX_PENDING_SELECTION_COUNT,
  MAX_PENDING_SELECTION_TEXT_CODE_POINTS,
  SelectionProvider,
  selectionTextCodePoints,
  useSelection,
  pendingSelectionStorageKey,
  settleStoredProjectSelections,
  type PendingSelectionEntry,
} from "./selection";

type Controls = ReturnType<typeof useSelection>;

const region: DrawableHighlightRegion = {
  page_index: 0,
  bbox_2d: [0, 0, 10, 10],
};

function rawSelection(viewerDocumentId: string, text: string, pageIndex = 0) {
  return createPendingSelection({
    identity: { type: "viewer", viewerDocumentId },
    document_title: `${viewerDocumentId}.pdf`,
    pages: [
      {
        page_index: pageIndex,
        rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }],
      },
    ],
    text,
  });
}

let harnessId = 0;
function renderHarness(
  ids: string[] = [],
  projectId = `project-${++harnessId}`,
): () => Controls {
  let controls: Controls | undefined;
  let nextId = 0;

  function Probe() {
    controls = useSelection();
    return null;
  }

  render(
    createElement(
      SelectionProvider,
      {
        idFactory: () => ids[nextId++] ?? `entry-${nextId}`,
        scope: { projectId },
      },
      createElement(Probe),
    ),
  );
  return () => {
    assert.ok(controls);
    return controls;
  };
}

test("provider reserves stable ordered entries and resolves them by ID", () => {
  const getControls = renderHarness(["a", "b"]);
  let firstId = "";
  let secondId = "";

  act(() => {
    const first = getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "first"),
    });
    const second = getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "second", 1),
    });
    assert.equal(first.ok, true);
    assert.equal(second.ok, true);
    if (first.ok) firstId = first.entry.id;
    if (second.ok) secondId = second.entry.id;
  });

  assert.deepEqual(
    getControls().pendingSelections.map(({ id, status }) => ({ id, status })),
    [
      { id: "a", status: "resolving" },
      { id: "b", status: "resolving" },
    ],
  );
  assert.notEqual(firstId, secondId);

  act(() => {
    const second = getControls().pendingSelections[1]!;
    assert.equal(
      getControls().resolvePendingSelection(secondId, {
        highlightRegions: [region],
        selection: { ...second.selection, text: "second resolved" },
      }),
      "resolved",
    );
    const first = getControls().pendingSelections[0]!;
    assert.equal(
      getControls().resolvePendingSelection(firstId, {
        highlightRegions: [region],
        selection: { ...first.selection, text: "first resolved" },
      }),
      "resolved",
    );
  });

  assert.deepEqual(
    getControls().pendingSelections.map(({ id, selection }) => ({
      id,
      text: selection.text,
    })),
    [
      { id: "a", text: "first resolved" },
      { id: "b", text: "second resolved" },
    ],
  );
});

test("provider removes only the captured IDs or matching document entries", () => {
  const getControls = renderHarness(["a1", "a2", "b1"]);

  act(() => {
    for (const [viewerDocumentId, backendDocumentId, text] of [
      ["viewer-a", "backend-a", "a one"],
      ["viewer-a", "backend-a", "a two"],
      ["viewer-b", "backend-b", "b one"],
    ] as const) {
      getControls().reservePendingSelection({
        backendDocumentId,
        highlightRegions: [region],
        rawSelection: rawSelection(viewerDocumentId, text),
      });
    }
  });

  let removed: PendingSelectionEntry[] = [];
  act(() => {
    removed = getControls().removeCapturedPendingSelections(["a2"]);
  });
  assert.deepEqual(
    removed.map(({ id }) => id),
    ["a2"],
  );
  assert.deepEqual(
    getControls().pendingSelections.map(({ id }) => id),
    ["a1", "b1"],
  );

  act(() =>
    getControls().removePendingSelectionsForDocument({
      backendDocumentId: "backend-a",
      viewerDocumentId: "unrelated-viewer-alias",
    }),
  );
  assert.deepEqual(
    getControls().pendingSelections.map(({ id }) => id),
    ["b1"],
  );
});

test("provider never reuses a removed ID and stale cleanup proves no ownership", () => {
  const getControls = renderHarness(["entry-a", "entry-a", "entry-b"]);
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "first"),
    });
  });
  assert.equal(getControls().pendingSelections[0]?.id, "entry-a");

  let firstRemoval: PendingSelectionEntry[] = [];
  act(() => {
    firstRemoval = getControls().removeCapturedPendingSelections(["entry-a"]);
  });
  assert.deepEqual(
    firstRemoval.map(({ id }) => id),
    ["entry-a"],
  );

  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-b", "later"),
    });
  });
  assert.equal(getControls().pendingSelections[0]?.id, "entry-b");
  assert.deepEqual(
    getControls().removeCapturedPendingSelections(["entry-a"]),
    [],
  );
  assert.equal(getControls().pendingSelections[0]?.id, "entry-b");
});

test("provider applies count and per-selection Unicode code-point limits atomically", () => {
  const getControls = renderHarness();
  assert.equal(selectionTextCodePoints("a😀"), 2);

  act(() => {
    for (let index = 0; index < MAX_PENDING_SELECTION_COUNT; index += 1) {
      assert.equal(
        getControls().reservePendingSelection({
          backendDocumentId: "backend-a",
          highlightRegions: [region],
          rawSelection: rawSelection("viewer-a", "x"),
        }).ok,
        true,
      );
    }
  });
  const beforeRejectedCount = getControls().pendingSelections;
  assert.deepEqual(
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "overflow"),
    }),
    { ok: false, reason: "count-limit" },
  );
  assert.equal(getControls().pendingSelections, beforeRejectedCount);

  const textLimitHarness = renderHarness(["large", "second", "rejected"]);
  act(() => {
    assert.equal(
      textLimitHarness().reservePendingSelection({
        backendDocumentId: "backend-a",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-a",
          `${"a".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS - 1)}😀`,
        ),
      }).ok,
      true,
    );
    assert.equal(
      textLimitHarness().reservePendingSelection({
        backendDocumentId: "backend-b",
        highlightRegions: [region],
        rawSelection: rawSelection(
          "viewer-b",
          "b".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS),
        ),
      }).ok,
      true,
    );
  });
  assert.equal(textLimitHarness().pendingSelections.length, 2);
  const beforeRejectedText = textLimitHarness().pendingSelections;
  assert.deepEqual(
    textLimitHarness().reservePendingSelection({
      backendDocumentId: "backend-b",
      highlightRegions: [region],
      rawSelection: rawSelection(
        "viewer-b",
        "z".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS + 1),
      ),
    }),
    { ok: false, reason: "raw-text-limit" },
  );
  assert.equal(textLimitHarness().pendingSelections, beforeRejectedText);
});

test("oversized resolved expansion settles as the ready raw fallback", () => {
  const getControls = renderHarness(["entry"]);
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "raw fallback"),
    });
  });
  const entry = getControls().pendingSelections[0]!;

  act(() => {
    assert.equal(
      getControls().resolvePendingSelection(entry.id, {
        highlightRegions: [region],
        selection: {
          ...entry.selection,
          text: "x".repeat(MAX_PENDING_SELECTION_TEXT_CODE_POINTS + 1),
        },
      }),
      "limit-fallback",
    );
  });

  assert.equal(getControls().pendingSelections[0]?.status, "ready");
  assert.equal(
    getControls().pendingSelections[0]?.selection.text,
    "raw fallback",
  );
});

test("identity-mismatched resolution is rejected without changing the reservation", () => {
  const getControls = renderHarness(["entry"]);
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "reserved text"),
    });
  });
  const reserved = getControls().pendingSelections[0]!;

  act(() => {
    assert.equal(
      getControls().resolvePendingSelection(reserved.id, {
        highlightRegions: [{ ...region, page_index: 3 }],
        selection: {
          ...reserved.selection,
          identity: {
            type: "backend",
            backendDocumentId: "backend-b",
            viewerDocumentId: "viewer-a",
          },
          text: "mismatched result",
        },
      }),
      "missing",
    );
  });

  assert.strictEqual(getControls().pendingSelections[0], reserved);
  assert.equal(reserved.status, "resolving");
  assert.equal(reserved.selection.text, "reserved text");
  assert.deepEqual(reserved.highlightRegions, [region]);
});

test("PDF comment buffers survive late resolution, reload, and empty dismissal", () => {
  const getControls = renderHarness(["commented"], "persisted-comments");
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "Exact original quote"),
    });
    getControls().beginPendingSelectionComment("commented");
    getControls().setPendingSelectionCommentBuffer(
      "commented",
      "Unchecked comment",
    );
    const entry = getControls().getPendingSelection("commented")!;
    getControls().resolvePendingSelection("commented", {
      selection: { ...entry.selection, text: "Expanded OCR context" },
      highlightRegions: [region],
    });
  });
  assert.equal(
    getControls().pendingSelections[0]?.commentBuffer,
    "Unchecked comment",
  );
  assert.equal(getControls().pendingSelections[0]?.comment, undefined);
  assert.equal(
    getControls().pendingSelections[0]?.rawSelection.text,
    "Exact original quote",
  );
  cleanup();
  const restored = renderHarness([], "persisted-comments");
  assert.equal(
    restored().pendingSelections[0]?.commentBuffer,
    "Unchecked comment",
  );
  assert.equal(
    restored().pendingSelections[0]?.selection.text,
    "Expanded OCR context",
  );
  assert.equal(restored().pendingSelections[0]?.needsDocumentRebind, true);
  act(() => restored().savePendingSelectionComment("commented"));
  assert.equal(restored().pendingSelections[0]?.comment, "Unchecked comment");
  assert.equal(restored().pendingSelections[0]?.commentBuffer, undefined);
  act(() => {
    restored().beginPendingSelectionComment("commented");
    restored().setPendingSelectionCommentBuffer("commented", "");
    restored().dismissPendingSelectionComment("commented");
  });
  assert.equal(restored().pendingSelections.length, 1);
  assert.equal(restored().pendingSelections[0]?.comment, null);
  cleanup();
  const cleared = renderHarness([], "persisted-comments");
  assert.equal(cleared().pendingSelections[0]?.comment, null);
  assert.equal(cleared().pendingSelections[0]?.commentBuffer, undefined);
});

test("PDF capture freezes comments and failed admission releases only its entries", () => {
  const getControls = renderHarness(["captured", "later"], "capture-comments");
  act(() => {
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "Captured quote"),
    });
    getControls().setPendingSelectionCommentBuffer("captured", "Saved");
    getControls().savePendingSelectionComment("captured");
    getControls().capturePendingSelections(["captured"], "submission-1");
    getControls().setPendingSelectionCommentBuffer(
      "captured",
      "Must not mutate",
    );
    getControls().removePendingSelection("captured");
    getControls().reservePendingSelection({
      backendDocumentId: "backend-a",
      highlightRegions: [region],
      rawSelection: rawSelection("viewer-a", "Later quote"),
    });
    getControls().capturePendingSelections(["later"], "submission-2");
  });
  assert.equal(getControls().pendingSelections[0]?.comment, "Saved");
  assert.equal(getControls().pendingSelections[0]?.commentBuffer, undefined);
  act(() => getControls().releasePendingSelections("submission-1"));
  assert.equal(getControls().pendingSelections[0]?.submissionId, undefined);
  assert.equal(
    getControls().pendingSelections[1]?.submissionId,
    "submission-2",
  );
  act(() => getControls().removeCapturedPendingSelections(["captured"]));
  assert.deepEqual(
    getControls().pendingSelections.map((entry) => entry.id),
    ["later"],
  );
  assert.equal(
    JSON.parse(
      localStorage.getItem(pendingSelectionStorageKey("capture-comments"))!,
    )[0].id,
    "later",
  );
});

test("admission settles persisted PDF ownership while its project is unmounted", () => {
  const getControls = renderHarness(["sent", "later"], "background-admission");
  act(() => {
    for (const text of ["Sent quote", "Later quote"])
      getControls().reservePendingSelection({
        backendDocumentId: "backend-a",
        highlightRegions: [region],
        rawSelection: rawSelection("viewer-a", text),
      });
    getControls().capturePendingSelections(["sent"], "accepted-submission");
    getControls().setPendingSelectionCommentBuffer(
      "later",
      "Unconfirmed later comment",
    );
  });
  cleanup();
  settleStoredProjectSelections(
    "background-admission",
    "accepted-submission",
    true,
  );
  const restored = renderHarness([], "background-admission");
  assert.deepEqual(
    restored().pendingSelections.map((entry) => entry.id),
    ["later"],
  );
  assert.equal(
    restored().pendingSelections[0]?.commentBuffer,
    "Unconfirmed later comment",
  );
});
