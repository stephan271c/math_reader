import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import { jsonResponse } from "@/test/fetch";
import { queryKeys } from "@/lib/query-keys";
import type { ChatThread } from "@/lib/chat/types";
import type { ChatSubmissionTarget } from "@/lib/workspace/visible-scope";
import {
  apiUrl,
  cachedProjectThread,
  context,
  createHarness,
  existingSubmissionTarget,
  liveEventStream,
  newSubmissionTarget,
  runEvent,
  threadFixture,
  threadId,
  workspaceCapture,
} from "./use-chat-actions.test-support";
import type { ChatActions } from "./use-chat-actions";

test("new-thread submit validates capture against its original threadless scope", async (t) => {
  const originalFetch = globalThis.fetch;
  let mutationCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") return jsonResponse([]);
    mutationCalls += 1;
    return new Response("Unexpected mutation", { status: 500 });
  };
  const harness = createHarness([], null);

  try {
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-stable",
        target: newSubmissionTarget("thread-stable"),
        text: "Question",
        workspaceCapture: workspaceCapture("thread-stable"),
      });
    });

    assert.equal(outcome.kind, "definitive-rejection");
    assert.match(outcome.error?.message ?? "", /visible PDF workspace changed/);
    assert.equal(mutationCalls, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("submit rejects blank text and destination identities before network work", async (t) => {
  const originalFetch = globalThis.fetch;
  let mutationCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") return jsonResponse([]);
    mutationCalls += 1;
    return new Response("Unexpected mutation", { status: 500 });
  };
  const harness = createHarness([]);
  const invalidSubmissions: Array<{
    expectedError: RegExp;
    humanMessageId: string;
    target: ChatSubmissionTarget;
    text: string;
    workspaceCapture: ReturnType<typeof workspaceCapture>;
  }> = [
    {
      expectedError: /empty chat message/,
      humanMessageId: "human-stable",
      target: existingSubmissionTarget(),
      text: " \n\t ",
      workspaceCapture: workspaceCapture(),
    },
    {
      expectedError: /without a project/,
      humanMessageId: "human-stable",
      target: existingSubmissionTarget(threadId, "   "),
      text: "Question",
      workspaceCapture: workspaceCapture(threadId, "   "),
    },
    {
      expectedError: /blank identity/,
      humanMessageId: "   ",
      target: existingSubmissionTarget(),
      text: "Question",
      workspaceCapture: workspaceCapture(),
    },
    {
      expectedError: /blank identity/,
      humanMessageId: "human-stable",
      target: existingSubmissionTarget(""),
      text: "Question",
      workspaceCapture: workspaceCapture(""),
    },
    {
      expectedError: /blank identity/,
      humanMessageId: "human-stable",
      target: newSubmissionTarget(""),
      text: "Question",
      workspaceCapture: workspaceCapture(null),
    },
  ];

  try {
    for (const invalid of invalidSubmissions) {
      let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
      await act(async () => {
        outcome = await harness.actions.submit({
          context,
          humanMessageId: invalid.humanMessageId,
          target: invalid.target,
          text: invalid.text,
          workspaceCapture: invalid.workspaceCapture,
        });
      });
      assert.equal(outcome.kind, "definitive-rejection");
      assert.match(outcome.error?.message ?? "", invalid.expectedError);
    }
    assert.equal(mutationCalls, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("unresolved new-thread transport failure remains ambiguous without a run", async (t) => {
  const originalFetch = globalThis.fetch;
  let ensureCalls = 0;
  let startCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "PUT") {
      ensureCalls += 1;
      throw new TypeError("offline");
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([], null);

  try {
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-stable",
        target: newSubmissionTarget("thread-stable"),
        text: "Question",
        workspaceCapture: workspaceCapture(null),
      });
    });
    assert.equal(outcome.kind, "ambiguous");
    assert.equal(ensureCalls, 1);
    assert.equal(startCalls, 0);
    assert.equal(outcome.createdThreadId, null);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("mismatched ensure responses never seed caches, navigate, or start a run", async (t) => {
  const originalFetch = globalThis.fetch;
  let startCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "PUT") {
      return jsonResponse(threadFixture("wrong-thread"));
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([], null);

  try {
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-stable",
        target: newSubmissionTarget("thread-stable"),
        text: "Question",
        workspaceCapture: workspaceCapture(null),
      });
    });
    assert.equal(outcome.kind, "ambiguous");
    assert.equal(startCalls, 0);
    assert.equal(
      harness.queryClient.getQueryData(
        queryKeys.chatThread(apiUrl, "thread-stable"),
      ),
      undefined,
    );
    assert.equal(harness.searchParams.get("threadId"), null);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("same-route new-thread submit selects and caches the proposed target id", async () => {
  const proposedThreadId = "thread-proposed";
  const canonicalCreatedThread = threadFixture(proposedThreadId);
  const live = liveEventStream(
    runEvent("idle", { threadId: proposedThreadId }),
  );
  const originalFetch = globalThis.fetch;
  let ensuredThreadId = "";
  let runThreadId = "";
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "PUT") {
      ensuredThreadId = url.pathname.split("/").at(-1) ?? "";
      return jsonResponse(canonicalCreatedThread);
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      runThreadId = url.pathname.split("/").at(-2) ?? "";
      return jsonResponse(
        { humanMessageId: "human-stable", threadId: proposedThreadId },
        { status: 202 },
      );
    }
    if (url.pathname.endsWith("/events")) return live.response;
    if (url.pathname.endsWith("/chat/threads")) {
      return jsonResponse([canonicalCreatedThread]);
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([], null);

  try {
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-stable",
        target: newSubmissionTarget(proposedThreadId),
        text: "Question",
        workspaceCapture: workspaceCapture(null),
      });
    });

    assert.equal(outcome.kind, "admitted");
    await waitFor(() =>
      assert.equal(harness.searchParams.get("threadId"), proposedThreadId),
    );
    assert.equal(ensuredThreadId, proposedThreadId);
    assert.equal(runThreadId, proposedThreadId);
    assert.equal(outcome.createdThreadId, proposedThreadId);
    assert.equal(
      harness.queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, proposedThreadId),
      )?.id,
      proposedThreadId,
    );
    assert.equal(
      cachedProjectThread(harness.queryClient, "project-1", proposedThreadId)
        ?.id,
      proposedThreadId,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("route replacement during thread ensure does not navigate the replacement route", async () => {
  const newThreadId = "thread-new";
  const canonicalCreatedThread = threadFixture(newThreadId);
  const originalFetch = globalThis.fetch;
  let resolveEnsure!: (response: Response) => void;
  let markEnsureStarted!: () => void;
  const ensureResponse = new Promise<Response>((resolve) => {
    resolveEnsure = resolve;
  });
  const ensureStarted = new Promise<void>((resolve) => {
    markEnsureStarted = resolve;
  });
  let ensuredThreadId = "";
  let runThreadId = "";
  let startCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "PUT") {
      ensuredThreadId = url.pathname.split("/").at(-1) ?? "";
      markEnsureStarted();
      return ensureResponse;
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      runThreadId = url.pathname.split("/").at(-2) ?? "";
      return jsonResponse(
        { humanMessageId: "human-stable", threadId: newThreadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/chat/threads")) {
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([], null);

  try {
    const sourceActions = harness.actions;
    let submission!: Promise<Awaited<ReturnType<ChatActions["submit"]>>>;
    act(() => {
      submission = sourceActions.submit({
        context,
        humanMessageId: "human-stable",
        target: newSubmissionTarget(newThreadId),
        text: "Question",
        workspaceCapture: workspaceCapture(null),
      });
    });
    await ensureStarted;
    harness.replaceRoute(
      new URLSearchParams({ apiUrl, projectId: "project-2" }),
    );
    await act(async () => {
      resolveEnsure(jsonResponse(canonicalCreatedThread));
      assert.equal((await submission).kind, "admitted");
    });

    assert.equal(startCalls, 1);
    assert.equal(ensuredThreadId, newThreadId);
    assert.equal(runThreadId, newThreadId);
    assert.deepEqual(
      harness.queryClient.getQueryData(
        queryKeys.chatThread(apiUrl, newThreadId),
      ),
      canonicalCreatedThread,
    );
    assert.deepEqual(
      cachedProjectThread(harness.queryClient, "project-1", newThreadId),
      canonicalCreatedThread,
    );
    assert.equal(harness.searchParams.get("projectId"), "project-2");
    assert.equal(harness.searchParams.get("threadId"), null);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});
