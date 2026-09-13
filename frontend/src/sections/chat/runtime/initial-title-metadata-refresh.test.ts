import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { isDeepStrictEqual } from "node:util";
import { act, fireEvent, waitFor, within } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  boundedWait,
  projectA,
  projectB,
  renderRuntimeHarness,
  threadA,
  threadC,
  threadFixture,
  waitForRemoteThread,
} from "./chat-runtime-test-support";
import { threadSummaryFixture } from "./chat-runtime-http-test-support";

test(
  "duplicate idle observation replaces an in-flight stale sidebar title request",
  { timeout: 5_000 },
  async (t) => {
    const serverThread = threadFixture(threadA, projectA);
    serverThread.title = "Provisional title";
    const otherProjectThread = threadFixture(threadC, projectB);
    const projectThreadRequests: Array<
      Readonly<{ limit: string | null; projectId: string }>
    > = [];
    let holdNextSidebarRequest = false;
    let releaseStaleResponse!: () => void;
    const staleResponseGate = new Promise<void>((resolve) => {
      releaseStaleResponse = resolve;
    });
    const harness = renderRuntimeHarness(t, {
      handleFetch: async (request) => {
        const url = new URL(request.url);
        const match = url.pathname.match(
          /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
        );
        if (request.method !== "GET" || !match) return undefined;
        const projectId = match[1];
        const limit = url.searchParams.get("limit");
        projectThreadRequests.push({ limit, projectId });
        if (
          !holdNextSidebarRequest ||
          projectId !== projectA ||
          limit !== "6"
        ) {
          return undefined;
        }
        holdNextSidebarRequest = false;
        const stalePayload = [serverThread]
          .filter((thread) => thread.project_id === projectId)
          .map(threadSummaryFixture);
        await staleResponseGate;
        return Response.json(stalePayload);
      },
      initialProjectId: projectA,
      initialThreadId: threadA,
      projectThreads: [serverThread, otherProjectThread],
      renderProjectNavigation: true,
    });
    await waitForRemoteThread(harness, threadA);
    const projectButton = await within(harness.container).findByRole("button", {
      name: "Project A",
    });
    if (projectButton.getAttribute("aria-expanded") !== "true") {
      fireEvent.click(projectButton);
    }
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.equal(
        within(harness.container).getAllByText("Provisional title").length,
        1,
      );
    }, boundedWait);
    const invalidationsBeforeTitle = harness.invalidatedQueryKeys.length;
    const observationRequestsBeforeTitle =
      harness.observationRequestCount(threadA);
    const messageCacheUpdatesBeforeTitle =
      harness.messageCacheUpdateCount(threadA);
    const stopRequestsBeforeTitle = harness.stopRequests.length;
    const projectBRequestsBeforeTitle = projectThreadRequests.filter(
      (request) => request.projectId === projectB,
    ).length;
    const sidebarRequestsBeforeRace = projectThreadRequests.filter(
      (request) => request.projectId === projectA && request.limit === "6",
    ).length;

    holdNextSidebarRequest = true;
    await act(async () => {
      harness.publishThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 0,
      });
    });
    await waitFor(() => {
      assert.equal(
        projectThreadRequests.filter(
          (request) => request.projectId === projectA && request.limit === "6",
        ).length,
        sidebarRequestsBeforeRace + 1,
      );
      assert.ok(harness.pendingQueryCount() > 0);
    }, boundedWait);

    serverThread.title = "Generated title";

    await act(async () => {
      harness.publishThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 0,
      });
    });

    await waitFor(() => {
      assert.equal(
        projectThreadRequests.filter(
          (request) => request.projectId === projectA && request.limit === "6",
        ).length,
        sidebarRequestsBeforeRace + 2,
      );
    }, boundedWait);

    await act(async () => {
      releaseStaleResponse();
      await Promise.resolve();
    });

    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.equal(
        within(harness.container).getAllByText("Generated title").length,
        1,
      );
      assert.ok(
        harness.invalidatedQueryKeys
          .slice(invalidationsBeforeTitle)
          .some((queryKey) =>
            isDeepStrictEqual(queryKey, queryKeys.projectThreadsRoot(projectA)),
          ),
      );
    }, boundedWait);
    const titleInvalidations = harness.invalidatedQueryKeys.slice(
      invalidationsBeforeTitle,
    );
    assert.ok(
      titleInvalidations.some((queryKey) =>
        isDeepStrictEqual(queryKey, queryKeys.projectArtifacts(projectA)),
      ),
    );
    assert.ok(
      titleInvalidations.every(
        (queryKey) =>
          isDeepStrictEqual(queryKey, queryKeys.projectThreadsRoot(projectA)) ||
          isDeepStrictEqual(queryKey, queryKeys.projectArtifacts(projectA)),
      ),
    );
    assert.equal(
      projectThreadRequests.filter((request) => request.projectId === projectB)
        .length,
      projectBRequestsBeforeTitle,
    );
    assert.equal(
      harness.observationRequestCount(threadA),
      observationRequestsBeforeTitle,
    );
    assert.equal(
      harness.messageCacheUpdateCount(threadA),
      messageCacheUpdatesBeforeTitle,
    );
    assert.equal(harness.stopRequests.length, stopRequestsBeforeTitle);
  },
);
