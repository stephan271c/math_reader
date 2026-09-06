import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { useState } from "react";
import { act, fireEvent, render, waitFor } from "@testing-library/react";

import { AttachmentReviewBadge } from "./attachment-review-badge";

test("hover followed by click keeps the interactive review open and deletion renumbers its rows", async () => {
  const edited: string[] = [];
  function Harness() {
    const [entries, setEntries] = useState(["first", "second", "third"]);
    return (
      <AttachmentReviewBadge
        kind="chat"
        entries={entries.map((id) => ({
          id,
          selectedText: `${id} exact quote`,
          comment: id === "third" ? "Third comment" : null,
          sourceLabel: "Assistant response",
          onEdit: () => edited.push(id),
          onDelete: () =>
            setEntries((current) => current.filter((value) => value !== id)),
        }))}
      />
    );
  }
  const view = render(<Harness />);
  const badge = view.getByRole("button", { name: "3 chat annotations" });
  fireEvent.pointerEnter(badge);
  fireEvent.click(badge);
  assert.equal(badge.getAttribute("aria-expanded"), "true");
  assert.equal(view.getAllByText("Selected text").length, 3);
  assert.equal(view.getAllByText("No comment").length, 2);
  fireEvent.click(
    view.getByRole("button", { name: "Delete chat annotation 2" }),
  );
  assert.equal(view.queryByText("second exact quote"), null);
  assert.ok(view.getByRole("button", { name: "2 chat annotations" }));
  fireEvent.click(
    view.getByRole("button", { name: "Edit chat annotation 2 comment" }),
  );
  assert.deepEqual(edited, ["third"]);
  await act(async () => {});
});

test("Escape closes the review without reopening from restored trigger focus, and sent review has no mutations", async () => {
  const view = render(
    <AttachmentReviewBadge
      kind="pdf"
      compact
      entries={[
        {
          id: "sent",
          selectedText: "Full original quote",
          comment: "Full saved comment",
          sourceLabel: "Paper · page 3",
        },
      ]}
    />,
  );
  const badge = view.getByRole("button", { name: "1 selection" });
  fireEvent.click(badge);
  assert.ok(view.getByText("Full original quote"));
  assert.ok(view.getByText("Full saved comment"));
  assert.equal(view.queryByRole("button", { name: /Edit|Delete/ }), null);
  fireEvent.keyDown(document, { key: "Escape" });
  await waitFor(() =>
    assert.equal(badge.getAttribute("aria-expanded"), "false"),
  );
  await act(async () => {
    badge.focus();
  });
  assert.equal(badge.getAttribute("aria-expanded"), "false");
});
