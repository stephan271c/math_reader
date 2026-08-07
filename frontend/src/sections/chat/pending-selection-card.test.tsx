import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { createPendingSelection } from "@/lib/chat/scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import { pendingSelectionHighlightOwnerKey } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { PendingSelectionCard } from "./pending-selection-card";

ensureCssModuleHooks();

function entry(status: PendingSelectionEntry["status"]): PendingSelectionEntry {
  const rawSelection = createPendingSelection({
    identity: {
      backendDocumentId: "backend-a",
      type: "backend",
      viewerDocumentId: "viewer-a",
    },
    pages: [{ page_index: 1, rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }] }],
    text: "Raw selected text",
  });
  return {
    backendDocumentId: "backend-a",
    highlightOwner: pendingSelectionHighlightOwnerKey("entry-a"),
    highlightRegions: [{ page_index: 1, bbox_2d: [0, 0, 10, 10] }],
    id: "entry-a",
    rawSelection,
    selection: { ...rawSelection, text: "Resolved selected text" },
    status,
    viewerDocumentId: "viewer-a",
  };
}

test("selection card shows compact provenance and its own clear action", async () => {
  let clearCount = 0;
  const view = render(
    createElement(PendingSelectionCard, {
      entry: entry("resolving"),
      onClear: () => {
        clearCount += 1;
      },
      title: "Paper A.pdf",
    }),
  );
  const card = view.getByRole("group", {
    name: "Selection: Raw selected text",
  });
  assert.ok(card);
  assert.match(card.className, /(?:^|\s)bg-card(?:\s|$)/);
  assert.doesNotMatch(card.className, /(?:^|\s)bg-brand\/5(?:\s|$)/);
  assert.match(view.container.textContent ?? "", /Selection/);
  assert.match(view.container.textContent ?? "", /Raw selected text/);
  assert.match(view.container.textContent ?? "", /Paper A\.pdf, page 2/);
  assert.doesNotMatch(
    view.container.textContent ?? "",
    /This selection will be sent|Preparing context/,
  );
  assert.ok(view.container.querySelector(".line-clamp-2"));

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: "Clear selection" }));
  assert.equal(clearCount, 1);

  view.rerender(
    createElement(PendingSelectionCard, {
      entry: entry("ready"),
      onClear: () => {
        clearCount += 1;
      },
      title: "Paper A.pdf",
    }),
  );
  assert.ok(
    view.getByRole("group", {
      name: "Selection: Resolved selected text",
    }),
  );
  assert.doesNotMatch(view.container.textContent ?? "", /Pending selection/);
  assert.match(view.container.textContent ?? "", /Resolved selected text/);
});
