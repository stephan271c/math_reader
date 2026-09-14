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

test("document actions expose details and remove without selecting the card", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(
      "div",
      { onClick: () => events.push("card") },
      createElement(DocumentActionMenu, {
        detailsAction: {
          label: "Processing details",
          onClick: () => events.push("details"),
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
  assert.deepEqual(
    within(view.getByRole("menu"))
      .getAllByRole("menuitem")
      .map((item) => item.textContent?.trim()),
    ["Processing details", "Remove"],
  );
  assert.deepEqual(events, []);

  await user.click(view.getByRole("menuitem", { name: "Processing details" }));
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["details"]);

  await user.click(
    view.getByRole("button", { name: "Document actions for Paper" }),
  );
  await user.click(view.getByRole("menuitem", { name: "Remove" }));
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["details", "remove"]);
});

test("document remove-only actions preserve disabled state and callback mapping", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const menu = (disabled: boolean) =>
    createElement(DocumentActionMenu, {
      disabled,
      documentTitle: "Closed Paper",
      removeAction: {
        label: "Remove Closed Paper",
        onClick: () => events.push("remove"),
      },
    });
  const view = render(menu(true));
  let trigger = view.getByRole("button", {
    name: "Document actions for Closed Paper",
  }) as HTMLButtonElement;
  assert.equal(trigger.disabled, true);

  view.rerender(menu(false));
  trigger = view.getByRole("button", {
    name: "Document actions for Closed Paper",
  }) as HTMLButtonElement;
  assert.equal(trigger.disabled, false);
  await user.click(trigger);
  await settleDeferredUpdates();

  const openMenu = view.getByRole("menu");
  assert.equal(
    within(openMenu).queryByRole("menuitem", { name: "Close" }),
    null,
  );
  const removeItem = within(openMenu).getByRole("menuitem", { name: "Remove" });

  await user.click(removeItem);
  assert.deepEqual(events, ["remove"]);
});
