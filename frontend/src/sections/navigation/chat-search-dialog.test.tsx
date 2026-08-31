import "@/test/dom-test-setup";

import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";

import type { ChatThreadSearchResultRead } from "@/lib/api-client/types.gen";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  createDeferred,
  initialData,
  installSidebarFetchMock,
  SidebarHarness,
  threadFixture,
} from "./navigation-sidebar-test-support";

function searchResult(
  projectId: string,
  projectName: string,
  index: number,
): ChatThreadSearchResultRead {
  return {
    excerpt: `Matching text ${index}`,
    project_id: projectId,
    project_name: projectName,
    thread_id: `${projectId}-thread-${index}`,
    title: `Search result ${index}`,
    updated_at: "2026-06-22T12:00:00.000Z",
    winning_message_id: `message-${index}`,
    winning_message_index: index,
    winning_message_role: "human",
  };
}

test("both navigation headers open one search dialog with the correct scope and navigation", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const threadsByProject = {
    "project-1": [threadFixture("project-1", 0)],
    "project-2": [threadFixture("project-2", 1)],
  };
  const requests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject,
    onSearchRequest: (url) => {
      requests.push(new URL(url));
      return url.searchParams.get("project_id") === "project-2"
        ? [searchResult("project-2", "Project 2", 1)]
        : [
            searchResult("project-1", "Project 1", 0),
            searchResult("project-2", "Project 2", 1),
          ];
    },
  });
  t.after(restoreFetch);
  let latestSearchParams = new URLSearchParams({ projectId: "project-1" });
  const user = userEvent.setup();
  const data = initialData({ projects, threads: undefined });
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  const globalTrigger = await view.findByRole("button", {
    name: "Search chats",
  });
  await user.click(globalTrigger);
  const dialog = view.getByRole("dialog", { name: "Search chats" });
  const globalInput = within(dialog).getByRole("combobox", {
    name: "Search chats",
  });
  await waitFor(() => assert.equal(document.activeElement, globalInput));
  assert.equal(globalInput.getAttribute("placeholder"), "Search all chats…");
  await within(dialog).findByText("Search result 0");
  assert.ok(within(dialog).getByText("Project 1"));
  assert.equal(requests[0]?.searchParams.has("q"), false);
  assert.equal(requests[0]?.searchParams.has("project_id"), false);

  await user.keyboard("[Escape]");
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  assert.equal(document.activeElement, globalTrigger);

  await user.click(globalTrigger);
  const reopenedInput = within(view.getByRole("dialog")).getByRole("combobox");
  await user.keyboard("[ArrowDown][Enter]");
  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-2");
    assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
  });
  assert.equal(view.queryByRole("dialog"), null);
  assert.notEqual(document.activeElement, reopenedInput);

  const scopedTrigger = await view.findByRole("button", {
    name: "Search chats",
  });
  await user.click(scopedTrigger);
  const scopedDialog = view.getByRole("dialog", { name: "Search chats" });
  const scopedInput = within(scopedDialog).getByRole("combobox");
  assert.equal(
    scopedInput.getAttribute("placeholder"),
    "Search chats in Project 2…",
  );
  await within(scopedDialog).findByText("Search result 1");
  assert.equal(requests.at(-1)?.searchParams.get("project_id"), "project-2");
  assert.equal(
    within(within(scopedDialog).getByRole("listbox")).queryByText("Project 2"),
    null,
  );

  await user.click(within(scopedDialog).getByRole("option"));
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
});

test("search debounces raw queries, retains results, and ignores stale responses", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const slowResponse = createDeferred<ChatThreadSearchResultRead[]>();
  const requests: string[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: [{ id: "project-1", name: "Project 1" }],
    threadsByProject: { "project-1": [threadFixture("project-1", 0)] },
    onSearchRequest: async (url) => {
      const query = url.searchParams.get("q") ?? "";
      requests.push(query);
      if (query === "slow") return slowResponse.promise;
      if (query === "error") {
        return Response.json({ error: { message: "failed" } }, { status: 500 });
      }
      if (query === "none") return [];
      return [
        searchResult("project-1", "Project 1", query.length === 0 ? 0 : 1),
      ];
    },
  });
  t.after(restoreFetch);
  const data = initialData();
  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: "projectId=project-1",
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByRole("button", { name: "Search chats" }));
  const input = view.getByRole("combobox", { name: "Search chats" });
  await view.findByText("Search result 0");
  await user.type(input, "slow");
  await new Promise((resolve) => setTimeout(resolve, 100));
  assert.deepEqual(requests, [""]);
  await waitFor(() => assert.deepEqual(requests, ["", "slow"]), {
    timeout: 1_000,
  });
  assert.ok(view.getByText("Search result 0"));
  assert.equal(
    view.getByText("Updating results…").getAttribute("role"),
    "status",
  );

  await user.clear(input);
  await user.type(input, "  newer query  ");
  await view.findByText("Search result 1");
  assert.equal(requests.at(-1), "  newer query  ");
  slowResponse.resolve([searchResult("project-1", "Project 1", 9)]);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(view.queryByText("Search result 9"), null);
  assert.ok(view.getByText("Search result 1"));

  await user.clear(input);
  await user.type(input, "none");
  assert.equal(
    (await view.findByText("No chats found.")).getAttribute("role"),
    "status",
  );

  await user.clear(input);
  await user.type(input, "error");
  await view.findByRole("alert");
  assert.match(view.getByRole("alert").textContent ?? "", /failed/i);

  await user.keyboard("[Escape]");
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
});

test("keyboard navigation scrolls only active options and Enter opens the visible result", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [{ id: "project-1", name: "Project 1" }];
  const threads = Array.from({ length: 10 }, (_, index) =>
    threadFixture("project-1", index),
  );
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: { "project-1": threads },
    onSearchRequest: () =>
      Array.from({ length: 10 }, (_, index) =>
        searchResult("project-1", "Project 1", index),
      ),
  });
  t.after(restoreFetch);

  const originalScrollIntoView = Object.getOwnPropertyDescriptor(
    HTMLElement.prototype,
    "scrollIntoView",
  );
  const scrolledOptions: HTMLElement[] = [];
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
    configurable: true,
    value(this: HTMLElement, options?: ScrollIntoViewOptions) {
      assert.deepEqual(options, { block: "nearest" });
      scrolledOptions.push(this);
    },
  });
  t.after(() => {
    if (originalScrollIntoView) {
      Object.defineProperty(
        HTMLElement.prototype,
        "scrollIntoView",
        originalScrollIntoView,
      );
    } else {
      delete (HTMLElement.prototype as { scrollIntoView?: unknown })
        .scrollIntoView;
    }
  });

  let latestSearchParams = new URLSearchParams({ projectId: "project-1" });
  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: initialData({ projects, threads }),
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Search chats" }));
  const input = view.getByRole("combobox", { name: "Search chats" });
  const options = await view.findAllByRole("option");
  assert.equal(options.length, 10);
  assert.equal(document.activeElement, input);

  await user.keyboard("[ArrowUp]");
  await waitFor(() => assert.equal(scrolledOptions.at(-1), options[9]));
  assert.equal(options[9]?.getAttribute("aria-selected"), "true");
  assert.equal(document.activeElement, input);

  const scrollCount = scrolledOptions.length;
  fireEvent.mouseMove(options[4]!);
  assert.equal(options[4]?.getAttribute("aria-selected"), "true");
  assert.equal(scrolledOptions.length, scrollCount);

  await user.keyboard("[ArrowDown]");
  await waitFor(() => assert.equal(scrolledOptions.at(-1), options[5]));
  assert.equal(options[5]?.getAttribute("aria-selected"), "true");
  assert.equal(document.activeElement, input);

  await user.keyboard("[Enter]");
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), "project-1-thread-5");
});
