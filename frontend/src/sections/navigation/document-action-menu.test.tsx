import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";

import { act, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { DocumentActionMenu } from "./document-action-menu";

async function settleDeferredUpdates() {
  await act(async () => {
    await new Promise<void>((resolve) => {
      requestAnimationFrame(() => resolve());
    });
  });
}

test("document actions expose close and remove without selecting the card", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(
      "div",
      { onClick: () => events.push("card") },
      createElement(DocumentActionMenu, {
        closeAction: {
          label: "Close Paper",
          onClick: () => events.push("close"),
        },
        documentTitle: "Paper",
        removeAction: {
          label: "Remove Paper",
          onClick: () => events.push("remove"),
        },
      }),
    ),
  );

  await user.click(
    view.getByRole("button", { name: "Document actions for Paper" }),
  );
  await settleDeferredUpdates();
  assert.equal(view.getByRole("menu").getAttribute("data-align"), "start");
  assert.deepEqual(
    within(view.getByRole("menu"))
      .getAllByRole("menuitem")
      .map((item) => item.textContent?.trim()),
    ["Close", "Remove"],
  );
  assert.deepEqual(events, []);

  await user.click(view.getByRole("menuitem", { name: "Close" }));
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["close"]);

  await user.click(
    view.getByRole("button", { name: "Document actions for Paper" }),
  );
  await user.click(view.getByRole("menuitem", { name: "Remove" }));
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["close", "remove"]);
});

test("local document actions expose close without a remove command", async () => {
  const user = userEvent.setup();
  const view = render(
    createElement(DocumentActionMenu, {
      closeAction: { label: "Close Local", onClick: () => {} },
      documentTitle: "Local",
    }),
  );

  await user.click(
    view.getByRole("button", { name: "Document actions for Local" }),
  );
  await settleDeferredUpdates();

  const menu = view.getByRole("menu");
  assert.ok(within(menu).getByRole("menuitem", { name: "Close" }));
  assert.equal(within(menu).queryByRole("menuitem", { name: "Remove" }), null);

  await user.keyboard("[Escape]");
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
});
