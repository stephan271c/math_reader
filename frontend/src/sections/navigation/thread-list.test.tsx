import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useState } from "react";

import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ThreadList, type ThreadListItem } from "./thread-list";

const thread: ThreadListItem = {
  id: "thread-1",
  preview: "Thread A (2)",
  title: "Thread A (2)",
};

test("thread list supports inline rename submission", async () => {
  const events: string[] = [];

  function Harness() {
    const [renamingThreadId, setRenamingThreadId] = useState<string | null>(
      null,
    );
    const [renameName, setRenameName] = useState("");
    return createElement(ThreadList, {
      activeThreadId: thread.id,
      deletingThreadId: null,
      loading: false,
      renameName,
      renamePending: false,
      renamingThreadId,
      threads: [thread],
      onDeleteThread: () => {},
      onRenameCancel: () => {
        setRenamingThreadId(null);
      },
      onRenameNameChange: setRenameName,
      onRenameSubmit: (target) => {
        events.push(`submit:${target.id}:${renameName}`);
      },
      onSelectThread: () => {},
      onStartRename: (target) => {
        events.push(`start:${target.id}`);
        setRenamingThreadId(target.id);
        setRenameName(target.title);
      },
    });
  }

  const user = userEvent.setup();
  const view = render(createElement(Harness));
  await user.click(
    view.getByRole("button", { name: "Rename thread Thread A (2)" }),
  );
  const input = view.getByRole("textbox", {
    name: "Rename thread Thread A (2)",
  });
  await user.clear(input);
  await user.type(input, "My fork{Enter}");

  assert.deepEqual(events, ["start:thread-1", "submit:thread-1:My fork"]);
});
