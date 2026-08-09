import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ProjectActionMenu } from "./ProjectActionMenu";

test("project actions map their label, alignment, and callbacks", async () => {
  const calls: string[] = [];
  let rowClicks = 0;
  const user = userEvent.setup();
  const view = render(
    <div onClick={() => (rowClicks += 1)}>
      <ProjectActionMenu
        projectName="Project A"
        onBeginProjectAction={() => calls.push("begin")}
        onDelete={() => calls.push("delete")}
        onRename={() => calls.push("rename")}
      />
    </div>,
  );
  const trigger = view.getByRole("button", {
    name: "Project actions for Project A",
  });

  await user.click(trigger);
  let menu = await view.findByRole("menu");
  assert.equal(menu.getAttribute("data-align"), "end");
  assert.deepEqual(
    within(menu)
      .getAllByRole("menuitem")
      .map((item) => item.textContent?.trim()),
    ["Rename", "Delete"],
  );
  await user.click(within(menu).getByRole("menuitem", { name: "Rename" }));
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));

  await user.click(trigger);
  menu = await view.findByRole("menu");
  await user.click(within(menu).getByRole("menuitem", { name: "Delete" }));

  assert.deepEqual(calls, ["begin", "rename", "begin", "delete"]);
  assert.equal(rowClicks, 0);
});
