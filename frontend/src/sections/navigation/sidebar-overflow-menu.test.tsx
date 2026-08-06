import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";

import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { SidebarOverflowMenu } from "./sidebar-overflow-menu";

test("sidebar overflow menus isolate row events and retain shared dropdown behavior", async () => {
  const rowEvents: string[] = [];
  const outsideEvents: string[] = [];
  const user = userEvent.setup();
  const view = render(
    <>
      <div
        onClick={() => rowEvents.push("click")}
        onMouseDown={() => rowEvents.push("mouse-down")}
        onPointerDown={() => rowEvents.push("pointer-down")}
      >
        <SidebarOverflowMenu triggerLabel="More row actions">
          {(actionSelection) => (
            <>
              <DropdownMenuItem
                textValue="First"
                onSelect={actionSelection(() => {})}
              >
                First
              </DropdownMenuItem>
              <DropdownMenuItem
                textValue="Second"
                onSelect={actionSelection(() => {})}
              >
                Second
              </DropdownMenuItem>
            </>
          )}
        </SidebarOverflowMenu>
      </div>
      <button type="button" onClick={() => outsideEvents.push("outside")}>
        Outside control
      </button>
    </>,
  );
  const trigger = view.getByRole("button", { name: "More row actions" });

  await user.click(trigger);
  const openMenu = view.getByRole("menu");
  assert.equal(openMenu.getAttribute("data-align"), "start");
  assert.deepEqual(rowEvents, []);

  fireEvent.pointerDown(openMenu);
  fireEvent.mouseDown(openMenu);
  fireEvent.click(openMenu);
  assert.deepEqual(rowEvents, []);

  await user.keyboard("[Escape]");
  act(() => trigger.focus());
  await user.keyboard("[ArrowDown]");
  const keyboardMenu = await view.findByRole("menu");
  const firstItem = within(keyboardMenu).getByRole("menuitem", {
    name: "First",
  });
  const secondItem = within(keyboardMenu).getByRole("menuitem", {
    name: "Second",
  });
  await waitFor(() => assert.equal(document.activeElement, firstItem));
  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, secondItem);
  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, firstItem);

  await user.click(view.getByRole("button", { name: "Outside control" }));
  assert.deepEqual(outsideEvents, ["outside"]);
  assert.deepEqual(rowEvents, []);
});

for (const [label, key] of [
  ["Enter", "[Enter]"],
  ["Space", " "],
] as const) {
  test(`sidebar overflow trigger opens with ${label}`, async () => {
    const user = userEvent.setup();
    const view = render(
      <SidebarOverflowMenu triggerLabel="More keyboard actions">
        {() => <DropdownMenuItem>Action</DropdownMenuItem>}
      </SidebarOverflowMenu>,
    );
    const trigger = view.getByRole("button", {
      name: "More keyboard actions",
    });

    act(() => trigger.focus());
    await user.keyboard(key);

    assert.ok(await view.findByRole("menu"));
  });
}

test("sidebar overflow action selection invokes once without restoring trigger focus", async () => {
  let actionCalls = 0;
  let focusTarget: HTMLButtonElement | null = null;
  const user = userEvent.setup();
  const view = render(
    <>
      <SidebarOverflowMenu triggerLabel="More actions">
        {(actionSelection) => (
          <DropdownMenuItem
            textValue="Act"
            onSelect={actionSelection(() => {
              actionCalls += 1;
              focusTarget?.focus();
            })}
          >
            Act
          </DropdownMenuItem>
        )}
      </SidebarOverflowMenu>
      <button
        type="button"
        ref={(element) => {
          focusTarget = element;
        }}
      >
        Action focus target
      </button>
    </>,
  );
  const trigger = view.getByRole("button", { name: "More actions" });

  await user.click(trigger);
  await user.click(view.getByRole("menuitem", { name: "Act" }));
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.equal(actionCalls, 1);
  assert.equal(document.activeElement, focusTarget);

  await user.click(trigger);
  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryByRole("menu"), null);
    assert.equal(document.activeElement, trigger);
  });
});
