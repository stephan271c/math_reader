import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";

import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "./dropdown-menu";

test("dropdown menu owns keyboard navigation and restores trigger focus", async () => {
  const user = userEvent.setup();
  const view = render(
    <DropdownMenu>
      <DropdownMenuTrigger>Actions</DropdownMenuTrigger>
      <DropdownMenuContent loop>
        <DropdownMenuItem>First</DropdownMenuItem>
        <DropdownMenuItem>Second</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>,
  );
  const trigger = view.getByRole("button", { name: "Actions" });

  act(() => trigger.focus());
  await user.keyboard("[ArrowDown]");
  const firstItem = await view.findByRole("menuitem", { name: "First" });
  const secondItem = view.getByRole("menuitem", { name: "Second" });
  await waitFor(() => assert.equal(document.activeElement, firstItem));

  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, secondItem);
  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, firstItem);

  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryByRole("menu"), null);
    assert.equal(document.activeElement, trigger);
  });
});
