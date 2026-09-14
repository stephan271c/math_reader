import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { CircleAlert, Pencil } from "lucide-react";

import { SidebarOverflowMenu } from "./sidebar-overflow-menu";

test("sidebar overflow menu maps label, alignment, row isolation, and action focus", async () => {
  const rowEvents: string[] = [];
  let actionCalls = 0;
  let triggerIntents = 0;
  let focusTarget: HTMLButtonElement | null = null;
  const user = userEvent.setup();
  const view = render(
    <>
      <div
        onClick={() => rowEvents.push("click")}
        onMouseDown={() => rowEvents.push("mouse-down")}
        onPointerDown={() => rowEvents.push("pointer-down")}
      >
        <SidebarOverflowMenu
          align="end"
          onTriggerIntent={() => {
            triggerIntents += 1;
          }}
          triggerLabel="More row actions"
        >
          <SidebarOverflowMenu.Item
            icon={Pencil}
            onAction={() => {
              actionCalls += 1;
              focusTarget?.focus();
            }}
          >
            Act
          </SidebarOverflowMenu.Item>
          <SidebarOverflowMenu.DestructiveItem
            icon={CircleAlert}
            onAction={() => {}}
          >
            Destroy
          </SidebarOverflowMenu.DestructiveItem>
        </SidebarOverflowMenu>
      </div>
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
  const trigger = view.getByRole("button", { name: "More row actions" });

  await user.click(trigger);
  const openMenu = view.getByRole("menu");
  assert.equal(openMenu.getAttribute("data-align"), "end");
  assert.equal(
    view
      .getByRole("menuitem", { name: "Destroy" })
      .classList.contains("text-red-600"),
    true,
  );
  assert.equal(triggerIntents, 1);
  assert.deepEqual(rowEvents, []);

  await user.click(view.getByRole("menuitem", { name: "Act" }));
  await waitFor(() => assert.equal(view.queryByRole("menu"), null));
  assert.equal(actionCalls, 1);
  assert.equal(document.activeElement, focusTarget);
  assert.deepEqual(rowEvents, []);
});
