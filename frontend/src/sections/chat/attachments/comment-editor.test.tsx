import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act } from "react";
import { fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  CommentEditorProvider,
  useCommentEditor,
  type CommentEditorConfig,
} from "./comment-editor";

function harness() {
  let controller: ReturnType<typeof useCommentEditor> | undefined;
  function Probe() {
    controller = useCommentEditor();
    return <button type="button">Outside</button>;
  }
  const view = render(
    <CommentEditorProvider>
      <Probe />
    </CommentEditorProvider>,
  );
  const events: string[] = [];
  const config: CommentEditorConfig = {
    key: "entry-a",
    initialValue: "",
    savedValue: "",
    onChange: (text) => events.push(`buffer:${text}`),
    onSave: (text) => events.push(`saved:${text}`),
    onDismissEmpty: () => events.push("dismiss-empty"),
    onDelete: () => events.push("delete"),
    getAnchorRect: () => new DOMRect(100, 100, 80, 20),
  };
  return { view, events, config, controls: () => controller! };
}

test("nonempty outside click, Escape, Send and another editor retain the unchecked buffer until checked", async () => {
  const { view, events, config, controls } = harness();
  await act(async () => {
    controls().open(config);
  });
  const field = view.getByRole("textbox", {
    name: "Add optional comment",
  }) as HTMLTextAreaElement;
  assert.equal(view.queryByRole("button", { name: "Save comment" }), null);
  await userEvent.setup().type(field, "Literal comment{Enter}second line");
  const outside = view.getByRole("button", { name: "Outside" });
  outside.focus();
  fireEvent.pointerDown(outside);
  assert.equal(document.activeElement, outside);
  fireEvent.keyDown(document, { key: "Escape" });
  await act(async () => {
    assert.equal(controls().guardSend(), false);
    assert.equal(controls().open({ ...config, key: "entry-b" }), false);
  });
  assert.equal(document.activeElement, field);
  assert.equal(field.value, "Literal comment\nsecond line");
  assert.equal(controls().activeKey, "entry-a");
  assert.match(view.getByRole("status").textContent!, /Save comment/);
  assert.equal(events.at(-1), "buffer:Literal comment\nsecond line");
  assert.equal(
    events.some(
      (event) => event.startsWith("saved:") || event === "dismiss-empty",
    ),
    false,
  );
  fireEvent.click(view.getByRole("button", { name: "Save comment" }));
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(events.at(-1), "saved:Literal comment\nsecond line");
});

test("clearing a reopened saved comment dismisses without a check and leaves the quotation intact", async () => {
  const { view, events, config, controls } = harness();
  await act(async () => {
    controls().open({
      ...config,
      initialValue: "Old saved value",
      savedValue: "Old saved value",
    });
  });
  const field = view.getByRole("textbox", { name: "Add optional comment" });
  await userEvent.setup().clear(field);
  fireEvent.keyUp(field, { key: "Backspace" });
  assert.equal(view.queryByRole("button", { name: "Save comment" }), null);
  fireEvent.keyDown(document, { key: "Escape" });
  assert.equal(view.queryByRole("dialog"), null);
  assert.deepEqual(events, ["buffer:", "dismiss-empty"]);
});

test("saved comments close unchanged, but re-edits require saving until reverted", async () => {
  const { view, events, config, controls } = harness();
  const user = userEvent.setup();
  await act(async () => {
    controls().open(config);
  });
  await user.type(view.getByRole("textbox"), "Saved comment");
  await user.click(view.getByRole("button", { name: "Save comment" }));
  const saved = {
    ...config,
    initialValue: "Saved comment",
    savedValue: "Saved comment",
  };
  await act(async () => {
    controls().open(saved);
  });
  await user.click(view.getByRole("button", { name: "Outside" }));
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(events.includes("dismiss-empty"), false);

  await act(async () => {
    controls().open(saved);
  });
  const field = view.getByRole("textbox");
  await user.type(field, " changed");
  await user.click(view.getByRole("button", { name: "Outside" }));
  assert.match(view.getByRole("status").textContent!, /Save comment/);
  await user.clear(field);
  await user.type(field, "Saved comment");
  await user.keyboard("{Escape}");
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(events.at(-1), "saved:Saved comment");

  await act(async () => {
    controls().open(saved);
    assert.equal(controls().guardSend(), true);
  });
  assert.equal(view.queryByRole("dialog"), null);
});

test("restored unsaved text still requires confirmation against the saved value", async () => {
  const { view, config, controls } = harness();
  await act(async () => {
    controls().open({
      ...config,
      initialValue: "Restored edit",
      savedValue: "Saved comment",
    });
  });
  await userEvent.setup().click(view.getByRole("button", { name: "Outside" }));
  assert.match(view.getByRole("status").textContent!, /Save comment/);
  await act(async () => {
    assert.equal(controls().guardSend(), false);
  });
});

test("navigation suspends without confirmation or data loss and trash explicitly deletes", async () => {
  const { view, events, config, controls } = harness();
  await act(async () => {
    controls().open({ ...config, initialValue: "Unchecked draft" });
  });
  await act(async () => {
    controls().suspend("entry-a");
  });
  assert.equal(view.queryByRole("dialog"), null);
  assert.deepEqual(events, []);
  await act(async () => {
    controls().open({ ...config, initialValue: "Unchecked draft" });
  });
  await waitFor(() =>
    assert.equal(
      document.activeElement,
      view.getByRole("textbox", { name: "Add optional comment" }),
    ),
  );
  await act(async () => {
    fireEvent.click(view.getByRole("button", { name: "Delete attachment" }));
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => resolve()),
    );
  });
  assert.deepEqual(events, ["delete"]);
  assert.equal(view.queryByRole("dialog"), null);
});
