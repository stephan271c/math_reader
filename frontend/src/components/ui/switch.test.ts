import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useState } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { Switch } from "./switch";

function ControlledSwitch({
  onChange,
}: {
  onChange: (checked: boolean) => void;
}) {
  const [checked, setChecked] = useState(false);

  return createElement(Switch, {
    "aria-label": "Show reasoning",
    checked,
    onCheckedChange: (nextChecked) => {
      setChecked(nextChecked);
      onChange(nextChecked);
    },
  });
}

test("Switch forwards application props for controlled use", async () => {
  const changes: boolean[] = [];
  const user = userEvent.setup();
  const { getByRole } = render(
    createElement(
      "div",
      null,
      createElement(ControlledSwitch, {
        onChange: (checked) => changes.push(checked),
      }),
      createElement(Switch, {
        "aria-label": "Disable proof steps",
        checked: true,
        disabled: true,
        onCheckedChange: () => changes.push(false),
      }),
    ),
  );
  const control = getByRole("switch", { name: "Show reasoning" });
  const disabledControl = getByRole("switch", { name: "Disable proof steps" });

  assert.equal(control.getAttribute("aria-checked"), "false");
  await user.click(control);

  assert.deepEqual(changes, [true]);
  assert.equal(control.getAttribute("aria-checked"), "true");
  assert.equal(disabledControl.getAttribute("aria-checked"), "true");
  assert.equal((disabledControl as HTMLButtonElement).disabled, true);
});
