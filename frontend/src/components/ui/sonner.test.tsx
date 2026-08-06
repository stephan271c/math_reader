import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, render, within } from "@testing-library/react";
import { toast } from "sonner";

import { Toaster } from "./sonner";

test("Toaster owns its presentation through unstyled class names", async (t) => {
  const originalMatchMedia = window.matchMedia;
  window.matchMedia = (query: string) =>
    ({
      addEventListener: () => undefined,
      addListener: () => undefined,
      dispatchEvent: () => false,
      matches: false,
      media: query,
      onchange: null,
      removeEventListener: () => undefined,
      removeListener: () => undefined,
    }) satisfies MediaQueryList;

  const toaster = render(<Toaster />);
  t.after(async () => {
    await act(async () => {
      toast.dismiss();
      toaster.unmount();
    });
    window.matchMedia = originalMatchMedia;
  });

  await act(async () => {
    toast("Theme contrast check", {
      description: "Toast description",
      action: { label: "Undo", onClick: () => undefined },
      cancel: { label: "Dismiss", onClick: () => undefined },
    });
  });

  const toastElement = (
    await within(document.body).findByText("Theme contrast check")
  ).closest<HTMLElement>("[data-sonner-toast]");
  assert.ok(toastElement);

  assert.equal(toastElement.getAttribute("data-styled"), "false");
  const toastClasses = toastElement.className.split(" ");
  assert.ok(toastClasses.includes("bg-toast"));
  assert.ok(toastClasses.includes("border-toast-border"));
  assert.ok(toastClasses.includes("text-toast-foreground"));
  assert.equal(toastElement.style.background, "");

  assert.ok(
    within(toastElement)
      .getByText("Toast description")
      .className.split(" ")
      .includes("text-toast-muted-foreground"),
  );
  assert.ok(
    within(toastElement)
      .getByRole("button", { name: "Undo" })
      .className.split(" ")
      .includes("bg-toast-action"),
  );
  assert.ok(
    within(toastElement)
      .getByRole("button", { name: "Dismiss" })
      .className.split(" ")
      .includes("bg-toast-cancel"),
  );
});
