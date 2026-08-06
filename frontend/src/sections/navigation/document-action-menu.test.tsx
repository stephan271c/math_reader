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

test("document remove-only actions preserve disabled and destructive presentation", async () => {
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
  assert.ok(removeItem.classList.contains("text-red-600"));
  assert.ok(removeItem.classList.contains("focus:bg-red-50"));

  await user.click(removeItem);
  assert.deepEqual(events, ["remove"]);
});
