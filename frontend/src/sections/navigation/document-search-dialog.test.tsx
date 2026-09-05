import "@/test/dom-test-setup";

import { act, fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import assert from "node:assert/strict";
import test from "node:test";
import { createElement, createRef } from "react";
import { withMockFetch, jsonResponse } from "@/test/fetch";
import type { ProjectDocumentSearchResultRead } from "@/lib/api-client/types.gen";
import { DocumentSearchDialog } from "./document-search-dialog";

function result(id: string): ProjectDocumentSearchResultRead {
  return {
    id,
    title: `Title ${id}`,
    original_filename: `${id}.pdf`,
    arxiv_id: null,
    metadata_status: "succeeded",
    processing_status: {
      phase: "ready",
      completed: 0,
      total: null,
      failure: null,
    },
  };
}

test("document search loads another page and opens the keyboard-selected document", async () => {
  const requests: URL[] = [];
  const selected: ProjectDocumentSearchResultRead[] = [];
  const closed: boolean[] = [];
  await withMockFetch(
    async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      assert.equal(url.pathname, "/api/v1/projects/project-a/documents/search");
      requests.push(url);
      return jsonResponse(
        url.searchParams.has("cursor")
          ? { items: [result("second")], next_cursor: null }
          : { items: [result("first")], next_cursor: "page-2" },
      );
    },
    async () => {
      const view = render(
        createElement(DocumentSearchDialog, {
          apiUrl: "http://api.test",
          open: true,
          restoreFocusRef: createRef<HTMLElement>(),
          scope: { projectId: "project-a", projectName: "Alpha" },
          onOpenChange: (open) => closed.push(open),
          onSelectResult: async (item) => {
            selected.push(item);
          },
        }),
      );
      try {
        const input = view.getByRole("combobox", {
          name: "Search document titles and concepts",
        });
        await waitFor(() => assert.equal(document.activeElement, input));
        await view.findByText("Title first");
        fireEvent.click(
          view.getByRole("button", { name: "Load more results" }),
        );
        await view.findByText("Title second");
        assert.equal(requests[1].searchParams.get("cursor"), "page-2");
        assert.equal(view.getAllByRole("option").length, 2);
        fireEvent.keyDown(input, { key: "ArrowDown" });
        fireEvent.keyDown(input, { key: "Enter" });
        assert.deepEqual(
          selected.map((item) => item.id),
          ["second"],
        );
        assert.deepEqual(closed, [false]);
      } finally {
        await act(async () => {
          view.unmount();
          await new Promise((resolve) => setTimeout(resolve, 0));
        });
      }
    },
  );
});

test("query and project changes cancel requests, hide old results, and reset continuation", async () => {
  let releaseOld!: (response: Response) => void;
  let oldSignal: AbortSignal | undefined;
  const requests: URL[] = [];
  await withMockFetch(
    async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      requests.push(url);
      if (url.searchParams.get("q") === "old") {
        oldSignal = request.signal;
        return new Promise<Response>((resolve) => {
          releaseOld = resolve;
        });
      }
      return jsonResponse({
        items: [
          result(
            url.pathname.includes("project-b")
              ? "beta"
              : url.searchParams.get("q") || "recent",
          ),
        ],
        next_cursor: "more",
      });
    },
    async () => {
      const props = {
        apiUrl: "http://api.test",
        open: true,
        restoreFocusRef: createRef<HTMLElement>(),
        onOpenChange: () => {},
        onSelectResult: async () => {},
      };
      const view = render(
        createElement(DocumentSearchDialog, {
          ...props,
          key: "project-a",
          scope: { projectId: "project-a", projectName: "Alpha" },
        }),
      );
      try {
        const user = userEvent.setup();
        const input = view.getByRole("combobox");
        await view.findByText("Title recent");
        await user.type(input, "old");
        await waitFor(() => assert.ok(releaseOld));
        await user.clear(input);
        await user.type(input, "new");
        assert.equal(view.queryByText("Title recent"), null);
        await view.findByText("Title new");
        assert.equal(oldSignal?.aborted, true);
        await act(async () => {
          releaseOld(
            jsonResponse({ items: [result("obsolete")], next_cursor: null }),
          );
        });
        assert.equal(view.queryByText("Title obsolete"), null);
        fireEvent.click(
          view.getByRole("button", { name: "Load more results" }),
        );
        view.rerender(
          createElement(DocumentSearchDialog, {
            ...props,
            key: "project-b",
            scope: { projectId: "project-b", projectName: "Beta" },
          }),
        );
        await view.findByText("Title beta");
        assert.equal(view.queryByText("Title new"), null);
        const beta = requests.find((url) => url.pathname.includes("project-b"));
        assert.ok(beta);
        assert.equal(beta.searchParams.has("cursor"), false);
        assert.equal(beta.searchParams.has("q"), false);
      } finally {
        await act(async () => {
          view.unmount();
          await new Promise((resolve) => setTimeout(resolve, 0));
        });
      }
    },
  );
});
