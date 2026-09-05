import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, render } from "@testing-library/react";

import { InfiniteScrollArea } from "./infinite-scroll-area";

test("infinite scrolling uses its own viewport, waits for requests, retries manually after errors, and stops at the end", async (t) => {
  const original = Object.getOwnPropertyDescriptor(
    globalThis,
    "IntersectionObserver",
  );
  const observations: Array<{
    options?: IntersectionObserverInit;
    trigger: (isIntersecting?: boolean) => void;
    disconnected: boolean;
  }> = [];
  class Observer {
    constructor(
      private callback: IntersectionObserverCallback,
      private options?: IntersectionObserverInit,
    ) {}
    disconnect() {
      observations.at(-1)!.disconnected = true;
    }
    observe(target: Element) {
      observations.push({
        options: this.options,
        disconnected: false,
        trigger: (isIntersecting = true) =>
          this.callback(
            [{ target, isIntersecting } as IntersectionObserverEntry],
            this as unknown as IntersectionObserver,
          ),
      });
    }
  }
  Object.defineProperty(globalThis, "IntersectionObserver", {
    configurable: true,
    value: Observer,
  });
  t.after(() => {
    if (original)
      Object.defineProperty(globalThis, "IntersectionObserver", original);
    else Reflect.deleteProperty(globalThis, "IntersectionObserver");
  });
  let requests = 0;
  const props = {
    hasMore: true,
    isFetchingMore: false,
    itemCount: 50,
    errorMessage: null as string | null,
    loadMore: () => {
      requests += 1;
    },
    loadingLabel: "Loading items…",
    loadMoreLabel: "Load more items",
    "data-testid": "list",
  };
  const view = render(
    <InfiniteScrollArea {...props}>First page</InfiniteScrollArea>,
  );
  assert.equal(observations[0].options?.root, view.getByTestId("list"));
  assert.equal(observations[0].options?.rootMargin, "120px 0px");
  await act(async () => observations[0].trigger(false));
  assert.equal(requests, 0);
  await act(async () => {
    observations[0].trigger();
    observations[0].trigger();
  });
  assert.equal(requests, 1);
  view.rerender(
    <InfiniteScrollArea {...props} isFetchingMore>
      First page
    </InfiniteScrollArea>,
  );
  assert.equal(view.getByRole("button").hasAttribute("disabled"), true);
  await act(async () => observations[0].trigger());
  assert.equal(requests, 1);

  view.rerender(
    <InfiniteScrollArea {...props} errorMessage="Could not load more items." />,
  );
  assert.equal(
    view.getByRole("alert").textContent,
    "Could not load more items.",
  );
  assert.equal(observations.length, 1);
  await act(async () => fireEvent.click(view.getByRole("button")));
  assert.equal(requests, 2);
  view.rerender(<InfiniteScrollArea {...props} isFetchingMore />);
  view.rerender(
    <InfiniteScrollArea {...props}>First and second pages</InfiniteScrollArea>,
  );
  assert.equal(observations.length, 2);
  await act(async () => observations[1].trigger());
  assert.equal(requests, 3);

  // A fast request can append rows without rendering the intermediate loading state.
  view.rerender(<InfiniteScrollArea {...props} itemCount={70} />);
  assert.equal(observations.length, 3);
  await act(async () => observations[2].trigger());
  assert.equal(requests, 4);

  view.rerender(
    <InfiniteScrollArea {...props} hasMore={false}>
      All pages
    </InfiniteScrollArea>,
  );
  await act(async () => observations[2].trigger());
  assert.equal(requests, 4);
  assert.equal(view.queryByRole("button"), null);
  view.unmount();
  assert.ok(observations.every(({ disconnected }) => disconnected));
});
