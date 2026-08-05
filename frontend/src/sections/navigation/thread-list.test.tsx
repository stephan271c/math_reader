import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement, useState } from "react";

import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ThreadList, type ThreadListItem } from "./thread-list";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";

const threadA: ThreadListItem = {
  id: canonicalThreadId("thread-1"),
  title: "Thread A (2)",
};

const threadB: ThreadListItem = {
  id: canonicalThreadId("thread-2"),
  title: "Thread B (3)",
};

test("thread cards keep the title primary and isolate the overflow menu from selection", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "",
        pending: false,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: (target) => events.push(`rename:${target.id}`),
        onSubmit: () => {},
      },
      threads: [threadA],
      onDeleteThread: (target) => events.push(`delete:${target.id}`),
      onSelectThread: (threadId) => events.push(`select:${threadId}`),
    }),
  );

  const titleButton = view.getByRole("button", {
    name: threadA.title,
  });
  const actionsButton = view.getByRole("button", {
    name: `Thread actions for ${threadA.title}`,
  });
  assert.equal(titleButton.getAttribute("aria-current"), "page");
  assert.equal(titleButton.querySelector("svg"), null);
  const title = titleButton.querySelector("p");
  assert.ok(title);
  assert.ok(title.classList.contains("truncate"));
  assert.equal(title.classList.contains("line-clamp-2"), false);
  assert.equal(
    view.queryByRole("button", { name: `Rename thread ${threadA.title}` }),
    null,
  );
  assert.equal(
    view.queryByRole("button", { name: `Delete thread ${threadA.title}` }),
    null,
  );

  await user.click(actionsButton);
  const menu = view.getByRole("menu");
  assert.equal(menu.getAttribute("data-align"), "start");
  assert.deepEqual(
    within(menu)
      .getAllByRole("menuitem")
      .map((item) => item.textContent?.trim()),
    ["Rename", "Delete"],
  );
  assert.deepEqual(events, []);

  await user.keyboard("[Escape]");
  await user.click(titleButton);
  assert.deepEqual(events, ["select:thread-1"]);
});

test("thread list supports keyboard rename start, editing, submission, and cancellation", async () => {
  const events: string[] = [];

  function Harness() {
    const [renamingThreadId, setRenamingThreadId] = useState<string | null>(
      null,
    );
    const [renameName, setRenameName] = useState("");
    return createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: renameName,
        pending: false,
        renamingThreadId,
        onCancel: () => {
          events.push("cancel");
          setRenamingThreadId(null);
        },
        onNameChange: setRenameName,
        onStart: (target) => {
          events.push(`start:${target.id}`);
          setRenamingThreadId(target.id);
          setRenameName(target.title);
        },
        onSubmit: (target) => {
          events.push(`submit:${target.id}:${renameName}`);
          setRenamingThreadId(null);
        },
      },
      threads: [threadA],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    });
  }

  const user = userEvent.setup();
  const view = render(createElement(Harness));
  const actionsButton = view.getByRole("button", {
    name: "Thread actions for Thread A (2)",
  });
  act(() => actionsButton.focus());
  await user.keyboard("[ArrowDown]");
  await user.keyboard("[Enter]");
  let input = view.getByRole("textbox", {
    name: "Rename thread Thread A (2)",
  });
  await waitFor(() => assert.equal(document.activeElement, input));
  await user.clear(input);
  await user.type(input, "My fork{Enter}");

  await user.click(
    view.getByRole("button", {
      name: "Thread actions for Thread A (2)",
    }),
  );
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  input = view.getByRole("textbox", {
    name: "Rename thread Thread A (2)",
  });
  await user.clear(input);
  await user.type(input, "Discarded name{Escape}");

  assert.deepEqual(events, [
    "start:thread-1",
    "submit:thread-1:My fork",
    "start:thread-1",
    "cancel",
  ]);
  assert.equal(
    view.queryAllByRole("textbox", {
      name: "Rename thread Thread A (2)",
    }).length,
    0,
  );
});

test("thread actions target the opened row without retaining a stale target", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "",
        pending: false,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: (target) => events.push(`rename:${target.id}`),
        onSubmit: () => {},
      },
      threads: [threadA, threadB],
      onDeleteThread: (target) => events.push(`delete:${target.id}`),
      onSelectThread: (threadId) => events.push(`select:${threadId}`),
    }),
  );

  await user.click(
    view.getByRole("button", {
      name: "Thread actions for Thread A (2)",
    }),
  );
  await user.keyboard("[Escape]");
  await user.click(
    view.getByRole("button", {
      name: "Thread actions for Thread B (3)",
    }),
  );
  const menu = view.getByRole("menu");
  await user.click(within(menu).getByRole("menuitem", { name: "Delete" }));

  assert.deepEqual(events, ["delete:thread-2"]);
  assert.equal(view.queryByRole("menu"), null);
});

test("thread overflow menu supports trigger keys, looping, and Escape focus restoration", async () => {
  const user = userEvent.setup();
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "",
        pending: false,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: () => {},
      },
      threads: [threadA],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    }),
  );
  const trigger = view.getByRole("button", {
    name: "Thread actions for Thread A (2)",
  });

  for (const key of ["[ArrowDown]", "[Enter]", " "]) {
    act(() => trigger.focus());
    await user.keyboard(key);
    const menu = await view.findByRole("menu");
    assert.ok(menu);
    await user.keyboard("[Escape]");
    await waitFor(() => {
      assert.equal(view.queryByRole("menu"), null);
      assert.equal(document.activeElement, trigger);
    });
  }

  await user.keyboard("[ArrowDown]");
  const menu = await view.findByRole("menu");
  const renameItem = within(menu).getByRole("menuitem", { name: "Rename" });
  const deleteItem = within(menu).getByRole("menuitem", { name: "Delete" });
  await waitFor(() => assert.equal(document.activeElement, renameItem));
  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, deleteItem);
  await user.keyboard("[ArrowDown]");
  assert.equal(document.activeElement, renameItem);
  await user.keyboard("[Escape]");
});

test("pending rename and delete state disable duplicate thread actions", async () => {
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "",
        pending: true,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: () => {},
      },
      threads: [threadA, threadB],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    }),
  );

  const actionButtons = view.getAllByRole("button", {
    name: /Thread actions for/,
  }) as HTMLButtonElement[];
  assert.ok(actionButtons.every((button) => button.disabled));

  view.rerender(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: threadB.id,
      loading: false,
      rename: {
        name: "",
        pending: false,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: () => {},
      },
      threads: [threadA, threadB],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    }),
  );

  assert.equal(
    (
      view.getByRole("button", {
        name: "Thread actions for Thread A (2)",
      }) as HTMLButtonElement
    ).disabled,
    false,
  );
  assert.equal(
    (
      view.getByRole("button", {
        name: "Thread actions for Thread B (3)",
      }) as HTMLButtonElement
    ).disabled,
    true,
  );
});

test("thread cards do not expose thread IDs in text or accessible names", () => {
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "",
        pending: false,
        renamingThreadId: null,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: () => {},
      },
      threads: [threadA],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    }),
  );

  assert.equal(view.queryByText(/thread-1/), null);
  for (const button of view.getAllByRole("button")) {
    assert.doesNotMatch(button.getAttribute("aria-label") ?? "", /thread-1/);
    assert.doesNotMatch(button.textContent ?? "", /thread-1/);
  }
});

test("pending thread rename shows a spinner and rejects duplicate submission", async () => {
  const submissions: string[] = [];

  function Harness() {
    const [pending, setPending] = useState(false);
    return createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: "My fork",
        pending,
        renamingThreadId: threadA.id,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: (target) => {
          submissions.push(target.id);
          setPending(true);
        },
      },
      threads: [threadA],
      onDeleteThread: () => {},
      onSelectThread: () => {},
    });
  }

  const user = userEvent.setup();
  const view = render(createElement(Harness));
  const input = view.getByRole("textbox", {
    name: "Rename thread Thread A (2)",
  }) as HTMLInputElement;
  const form = input.closest("form");
  assert.ok(form);

  await user.type(input, "{Enter}");

  assert.equal(input.disabled, true);
  assert.ok(form.querySelector(".animate-spin"));
  fireEvent.submit(form);
  fireEvent.blur(form, { relatedTarget: null });
  assert.deepEqual(submissions, ["thread-1"]);
});
