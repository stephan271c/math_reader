import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ArtifactActionMenu } from "./artifact-action-menu";

async function settleDeferredUpdates() {
  await act(async () => {
    await new Promise<void>((resolve) => {
      requestAnimationFrame(() => resolve());
    });
  });
}

test("artifact actions expose icon-labeled rename and remove commands", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    <ArtifactActionMenu
      artifactTitle="Reading notes"
      disabled={false}
      onRemove={() => events.push("remove")}
      onRename={() => events.push("rename")}
    />,
  );

  const trigger = view.getByRole("button", {
    name: "Artifact actions for Reading notes",
  });
  await user.click(trigger);
  await settleDeferredUpdates();
  const menu = view.getByRole("menu");
  const rename = within(menu).getByRole("menuitem", { name: "Rename" });
  const remove = within(menu).getByRole("menuitem", { name: "Remove" });
  assert.equal(rename.querySelectorAll("svg").length, 1);
  assert.equal(remove.querySelectorAll("svg").length, 1);

  await user.click(rename);
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["rename"]);

  await user.click(trigger);
  await user.click(view.getByRole("menuitem", { name: "Remove" }));
  await settleDeferredUpdates();
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.deepEqual(events, ["rename", "remove"]);
});
