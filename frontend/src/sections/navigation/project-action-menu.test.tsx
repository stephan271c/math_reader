import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ProjectActionMenu } from "./ProjectActionMenu";

for (const [label, open] of [
  [
    "pointer",
    async (user: ReturnType<typeof userEvent.setup>) =>
      user.click(document.activeElement!),
  ],
  [
    "Enter",
    async (user: ReturnType<typeof userEvent.setup>) =>
      user.keyboard("[Enter]"),
  ],
  [
    "Space",
    async (user: ReturnType<typeof userEvent.setup>) => user.keyboard(" "),
  ],
  [
    "ArrowDown",
    async (user: ReturnType<typeof userEvent.setup>) =>
      user.keyboard("[ArrowDown]"),
  ],
] as const) {
  test(`project action trigger shares ${label} intent and end alignment`, async () => {
    let triggerIntents = 0;
    let rowClicks = 0;
    const user = userEvent.setup();
    const view = render(
      <div onClick={() => (rowClicks += 1)}>
        <ProjectActionMenu
          projectName="Project A"
          onBeginProjectAction={() => (triggerIntents += 1)}
          onDelete={() => undefined}
          onRename={() => undefined}
        />
      </div>,
    );
    const trigger = view.getByRole("button", {
      name: "Project actions for Project A",
    });

    act(() => trigger.focus());
    await open(user);

    const menu = await view.findByRole("menu");
    assert.equal(menu.getAttribute("data-align"), "end");
    assert.equal(triggerIntents, 1);
    assert.equal(rowClicks, 0);
  });
}

for (const actionName of ["Rename", "Delete"] as const) {
  test(`project ${actionName.toLowerCase()} preserves action-owned focus`, async () => {
    let actionCalls = 0;
    let focusTarget: HTMLButtonElement | null = null;
    const user = userEvent.setup();
    const view = render(
      <>
        <ProjectActionMenu
          projectName="Project A"
          onDelete={() => {
            if (actionName !== "Delete") return;
            actionCalls += 1;
            focusTarget?.focus();
          }}
          onRename={() => {
            if (actionName !== "Rename") return;
            actionCalls += 1;
            focusTarget?.focus();
          }}
        />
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

    await user.click(
      view.getByRole("button", { name: "Project actions for Project A" }),
    );
    await user.click(view.getByRole("menuitem", { name: actionName }));

    await waitFor(() => assert.equal(view.queryByRole("menu"), null));
    assert.equal(actionCalls, 1);
    assert.equal(document.activeElement, focusTarget);
  });
}
