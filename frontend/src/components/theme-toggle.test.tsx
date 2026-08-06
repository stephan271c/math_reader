import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ThemeToggle } from "@/components/theme-toggle";
import { ThemeProvider } from "@/providers/theme-provider";

async function renderThemeToggle() {
  let view!: ReturnType<typeof render>;
  await act(async () => {
    view = render(
      createElement(ThemeProvider, null, createElement(ThemeToggle)),
    );
  });
  return view;
}

test("starts in light mode without a saved preference and toggles binary modes", async () => {
  const user = userEvent.setup();
  const view = await renderThemeToggle();
  const darkAction = await view.findByRole("button", {
    name: "Switch to dark mode",
  });

  assert.equal(document.documentElement.classList.contains("dark"), false);
  assert.equal(document.documentElement.style.colorScheme, "light");
  assert.equal(localStorage.getItem("theme"), null);

  await user.click(darkAction);
  await view.findByRole("button", { name: "Switch to light mode" });
  assert.equal(document.documentElement.classList.contains("dark"), true);
  assert.equal(document.documentElement.style.colorScheme, "dark");
  assert.equal(localStorage.getItem("theme"), "dark");

  await user.click(view.getByRole("button", { name: "Switch to light mode" }));
  await view.findByRole("button", { name: "Switch to dark mode" });
  assert.equal(document.documentElement.classList.contains("dark"), false);
  assert.equal(document.documentElement.style.colorScheme, "light");
  assert.equal(localStorage.getItem("theme"), "light");
});

test("restores saved dark and light preferences across remounts", async () => {
  localStorage.setItem("theme", "dark");
  const darkView = await renderThemeToggle();
  await darkView.findByRole("button", { name: "Switch to light mode" });
  assert.equal(document.documentElement.classList.contains("dark"), true);
  assert.equal(document.documentElement.style.colorScheme, "dark");

  await act(async () => darkView.unmount());
  localStorage.setItem("theme", "light");
  const lightView = await renderThemeToggle();
  await lightView.findByRole("button", { name: "Switch to dark mode" });
  assert.equal(document.documentElement.classList.contains("dark"), false);
  assert.equal(document.documentElement.style.colorScheme, "light");
});
