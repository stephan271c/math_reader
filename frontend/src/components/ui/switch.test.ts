import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, Fragment, useState } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { Switch } from "./switch";

function ControlledSwitch({
  disabled = false,
  id = "switch-control",
  label,
  onChange,
}: {
  disabled?: boolean;
  id?: string;
  label?: string;
  onChange: (checked: boolean) => void;
}) {
  const [checked, setChecked] = useState(false);
  const control = createElement(Switch, {
    "aria-label": label ? undefined : "Show reasoning",
    checked,
    disabled,
    id,
    onCheckedChange: (nextChecked) => {
      setChecked(nextChecked);
      onChange(nextChecked);
    },
  });

  return label
    ? createElement(
        Fragment,
        null,
        createElement("label", { htmlFor: id }, label),
        control,
      )
    : control;
}

test("Switch follows controlled checked state", () => {
  const { getByRole, rerender } = render(
    createElement(Switch, {
      "aria-label": "Show reasoning",
      checked: false,
      onCheckedChange: () => {},
    }),
  );
  const control = getByRole("switch", { name: "Show reasoning" });

  assert.equal(control.getAttribute("aria-checked"), "false");

  rerender(
    createElement(Switch, {
      "aria-label": "Show reasoning",
      checked: true,
      onCheckedChange: () => {},
    }),
  );

  assert.equal(control.getAttribute("aria-checked"), "true");
});

test("Switch calls onCheckedChange from pointer interaction", async () => {
  const changes: boolean[] = [];
  const user = userEvent.setup();
  const { getByRole } = render(
    createElement(ControlledSwitch, {
      onChange: (checked) => changes.push(checked),
    }),
  );
  const control = getByRole("switch", { name: "Show reasoning" });

  await user.click(control);
  assert.deepEqual(changes, [true]);
  assert.equal(control.getAttribute("aria-checked"), "true");

  await user.click(control);
  assert.deepEqual(changes, [true, false]);
  assert.equal(control.getAttribute("aria-checked"), "false");
});

test("Switch disabled state prevents interaction", async () => {
  const changes: boolean[] = [];
  const user = userEvent.setup();
  const { getByRole } = render(
    createElement(ControlledSwitch, {
      disabled: true,
      onChange: (checked) => changes.push(checked),
    }),
  );
  const control = getByRole("switch", { name: "Show reasoning" });

  await user.click(control);

  assert.deepEqual(changes, []);
  assert.equal(control.getAttribute("aria-checked"), "false");
  assert.equal((control as HTMLButtonElement).disabled, true);
});

test("Switch supports label association with caller-provided id", async () => {
  const changes: boolean[] = [];
  const user = userEvent.setup();
  const { getByLabelText, getByText } = render(
    createElement(ControlledSwitch, {
      id: "hide-steps",
      label: "Hide steps",
      onChange: (checked) => changes.push(checked),
    }),
  );
  const control = getByLabelText("Hide steps");

  await user.click(getByText("Hide steps"));

  assert.equal(control.getAttribute("role"), "switch");
  assert.deepEqual(changes, [true]);
  assert.equal(control.getAttribute("aria-checked"), "true");
});

test("Switch toggles from keyboard input", async () => {
  const changes: boolean[] = [];
  const user = userEvent.setup();
  const { getByRole } = render(
    createElement(ControlledSwitch, {
      onChange: (checked) => changes.push(checked),
    }),
  );
  const control = getByRole("switch", { name: "Show reasoning" });

  control.focus();
  await user.keyboard("[Space]");

  assert.equal(document.activeElement, control);
  assert.deepEqual(changes, [true]);
  assert.equal(control.getAttribute("aria-checked"), "true");
});
