import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useState } from "react";

import { fireEvent, render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ThreadList, type ThreadListItem } from "./thread-list";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";

const threadA: ThreadListItem = {
  id: canonicalThreadId("thread-1"),
  preview: "Thread A (2)",
  title: "Thread A (2)",
};

const threadB: ThreadListItem = {
  id: canonicalThreadId("thread-2"),
  preview: "Thread B (3)",
  title: "Thread B (3)",
};

test("thread list supports rename start, editing, submission, and cancellation", async () => {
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
  await user.click(
    view.getByRole("button", { name: "Rename thread Thread A (2)" }),
  );
  let input = view.getByRole("textbox", {
    name: "Rename thread Thread A (2)",
  });
  await user.clear(input);
  await user.type(input, "My fork{Enter}");

  await user.click(
    view.getByRole("button", { name: "Rename thread Thread A (2)" }),
  );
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

test("thread selection and deletion remain available beside a rename draft", async () => {
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(ThreadList, {
      activeThreadId: threadA.id,
      deletingThreadId: null,
      loading: false,
      rename: {
        name: threadA.title,
        pending: false,
        renamingThreadId: threadA.id,
        onCancel: () => {},
        onNameChange: () => {},
        onStart: () => {},
        onSubmit: () => {},
      },
      threads: [threadA, threadB],
      onDeleteThread: (target) => events.push(`delete:${target.id}`),
      onSelectThread: (threadId) => events.push(`select:${threadId}`),
    }),
  );

  const selectThreadButton = view.getByText(threadB.preview).closest("button");
  assert.ok(selectThreadButton);
  await user.click(selectThreadButton);
  await user.click(
    view.getByRole("button", { name: "Delete thread Thread B (3)" }),
  );

  assert.deepEqual(events, ["select:thread-2", "delete:thread-2"]);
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
