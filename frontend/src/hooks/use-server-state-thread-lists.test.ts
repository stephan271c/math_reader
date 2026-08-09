import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";

import {
  assertProjectThreadsInfiniteProfile,
  createTestQueryClient,
  ProjectThreadsInfiniteProbe,
  type ProjectThreadsInfiniteSnapshot,
  QueryHarness,
  threadSummaryFixture,
} from "@/test/use-server-state-harness";

test("useProjectThreadsInfinite folder profile fetches 6 then appends 10 from rendered offset", async (t) => {
  await assertProjectThreadsInfiniteProfile(t, {
    appendLimit: 11,
    expectedFinalThreadCount: 15,
    expectedInitialThreadCount: 5,
    initialLimit: 6,
    profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
  });
});

test("useProjectThreadsInfinite selected history profile fetches 51 then appends 10 from rendered offset", async (t) => {
  await assertProjectThreadsInfiniteProfile(t, {
    appendLimit: 11,
    expectedFinalThreadCount: 60,
    expectedInitialThreadCount: 50,
    initialLimit: 51,
    profile: SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  });
});

test("useProjectThreadsInfinite stops when the server returns no over-fetch row", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestUrls: URL[] = [];
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };
  const { initialLimit, initialVisibleCount } =
    PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.pagination;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requestUrls.push(url);
    return Response.json(
      Array.from({ length: initialVisibleCount }, (_, index) =>
        threadSummaryFixture(index),
      ),
    );
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(ProjectThreadsInfiniteProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => {
          latestSnapshot.current = snapshot;
        },
        profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
        projectId: "project-1",
      }),
    ),
  );

  try {
    await waitFor(() => {
      assert.equal(latestSnapshot.current?.threads.length, initialVisibleCount);
      assert.equal(latestSnapshot.current?.hasMore, false);
    });
    assert.equal(requestUrls[0].searchParams.get("offset"), "0");
    assert.equal(
      requestUrls[0].searchParams.get("limit"),
      String(initialLimit),
    );

    await act(async () => {
      latestSnapshot.current?.loadMore();
    });

    assert.equal(requestUrls.length, 1);
  } finally {
    view.unmount();
  }
});

test("useProjectThreadsInfinite updates rendered rows after same-page cache changes", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const offset = Number(url.searchParams.get("offset") ?? "0");
    const limit = Number(url.searchParams.get("limit") ?? "0");
    return Response.json(
      Array.from({ length: limit }, (_, index) =>
        threadSummaryFixture(offset + index),
      ),
    );
  };

  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectThreadsInfiniteProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => {
          latestSnapshot.current = snapshot;
        },
        profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
        projectId: "project-1",
      }),
    ),
  );

  try {
    await waitFor(() => {
      assert.deepEqual(
        latestSnapshot.current?.threads.map((thread) => thread.id),
        ["thread-0", "thread-1", "thread-2", "thread-3", "thread-4"],
      );
    });

    await act(async () => {
      queryClient.setQueryData<ProjectThreadInfiniteData>(
        queryKeys.projectThreadsInfinite(
          "http://api.test",
          "project-1",
          PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.key,
        ),
        (data) => {
          assert.ok(data);
          return {
            ...data,
            pages: [
              Array.from({ length: 6 }, (_, index) =>
                threadSummaryFixture(100 + index),
              ),
            ],
          };
        },
      );
    });

    await waitFor(() => {
      assert.deepEqual(
        latestSnapshot.current?.threads.map((thread) => thread.id),
        ["thread-100", "thread-101", "thread-102", "thread-103", "thread-104"],
      );
    });
  } finally {
    view.unmount();
  }
});
