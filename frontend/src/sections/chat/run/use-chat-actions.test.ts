import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";
import { act, waitFor } from "@testing-library/react";

import { jsonResponse } from "@/test/fetch";
import { ApiError } from "@/lib/api/errors";
import { queryKeys } from "@/lib/query-keys";
import type { ChatThread, Message } from "@/lib/chat/types";
import {
  apiUrl,
  assistant,
  cachedProjectThread,
  context,
  contextWithSelection,
  createHarness,
  existingSubmissionTarget,
  human,
  invalidationForQueryKey,
  liveEventStream,
  newSubmissionTarget,
  now,
  recordQueryInvalidations,
  runEvent,
  threadFixture,
  threadId,
  workspaceCapture,
  type InvalidationFilters,
} from "./use-chat-actions.test-support";
import type { ChatActions } from "./use-chat-actions";

test("204 Stop ends request pending while backend running status remains authoritative", async () => {
  const live = liveEventStream(
    runEvent("running", {
      assistant: {
        id: "assistant-live",
        metadata: {},
        parts: [{ type: "text", text: "partial" }],
      },
    }),
  );
  const originalFetch = globalThis.fetch;
  let stopCalls = 0;
  let regenerateCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "DELETE" && url.pathname.endsWith("/runs/current")) {
      stopCalls += 1;
      return new Response(null, { status: 204 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
      return jsonResponse(
        { humanMessageId: "human-1", threadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: null,
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([human("human-1", "Question")]);

  try {
    await waitFor(() => assert.equal(harness.actions.canStop, true));
    await act(async () => {
      assert.equal(await harness.actions.stop(), true);
    });
    assert.equal(stopCalls, 1);
    assert.equal(harness.actions.isStopPending, false);
    assert.equal(harness.actions.isBusy, true);
    assert.equal(harness.actions.isRunning, true);
    assert.equal(harness.actions.canStop, true);

    act(() => {
      live.emit(
        "thread.run.cancelled",
        runEvent("cancelled", {
          runId: "run-1",
        }),
      );
      live.emit("thread.run.idle", {
        threadId,
        runId: "run-1",
        regeneration: {
          availability: "eligible",
          target: {
            expectedAssistantMessageId: null,
            humanMessageId: "human-1",
          },
        },
      });
    });
    await waitFor(() => {
      assert.equal(harness.actions.isStopPending, false);
      assert.equal(harness.actions.isBusy, false);
    });

    await act(async () => {
      assert.equal(
        await harness.actions.regenerate(
          {
            expectedAssistantMessageId: null,
            humanMessageId: "human-1",
          },
          { agentReasoningEffort: "default" },
        ),
        true,
      );
    });
    assert.equal(regenerateCalls, 1);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

const regenerationDispatchScenarios = [
  {
    name: "answered target",
    target: {
      expectedAssistantMessageId: "assistant-target",
      humanMessageId: "human-target",
    },
    initialMessages: [
      human("human-target", "Target question"),
      assistant("assistant-target", "Target answer"),
      human("human-later", "Later question"),
      assistant("assistant-later", "Later answer"),
    ],
  },
  {
    name: "nullable target",
    target: {
      expectedAssistantMessageId: null,
      humanMessageId: "human-target",
    },
    initialMessages: [
      human("human-target", "Unanswered target question"),
      human("human-later", "Later question"),
      assistant("assistant-later", "Later answer"),
    ],
  },
] as const;

for (const scenario of regenerationDispatchScenarios) {
  test(`regenerate dispatches the exact backend ${scenario.name} without a canonical-tail preflight`, async (t) => {
    const { initialMessages, target } = scenario;
    const live = liveEventStream(
      runEvent("idle", {
        regeneration: { availability: "eligible", target },
      }),
    );
    const originalFetch = globalThis.fetch;
    let regenerateCalls = 0;
    let regenerateBody: Record<string, unknown> = {};
    let regenerateUrl = "";
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/events")) return live.response;
      if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
        regenerateCalls += 1;
        regenerateUrl = request.url;
        regenerateBody = (await request.clone().json()) as Record<
          string,
          unknown
        >;
        return jsonResponse(
          { humanMessageId: target.humanMessageId, threadId },
          { status: 202 },
        );
      }
      return new Response("Unexpected request", { status: 500 });
    };
    const harness = createHarness([...initialMessages]);
    const invalidations = recordQueryInvalidations(t, harness.queryClient);

    try {
      await waitFor(() =>
        assert.equal(harness.actions.regeneration.availability, "eligible"),
      );
      await act(async () => {
        assert.equal(
          await harness.actions.regenerate(target, {
            agentReasoningEffort: "default",
          }),
          true,
        );
      });

      assert.equal(regenerateCalls, 1);
      assert.equal(
        regenerateUrl,
        `${apiUrl}/api/v1/chat/threads/${threadId}/messages/${target.humanMessageId}/regenerate`,
      );
      assert.equal(
        regenerateBody.expected_assistant_message_id,
        target.expectedAssistantMessageId,
      );
      assert.equal(
        invalidationForQueryKey(
          invalidations,
          queryKeys.chatThread(apiUrl, threadId),
        ),
        undefined,
      );
      assert.equal(
        invalidationForQueryKey(
          invalidations,
          queryKeys.projectThreadsRoot(apiUrl, "project-1"),
        ),
        undefined,
      );
      assert.deepEqual(harness.actions.canonicalMessages, initialMessages);
    } finally {
      harness.unmount();
      globalThis.fetch = originalFetch;
      harness.queryClient.clear();
    }
  });
}

test("regenerate rejects targets that differ from the current backend target", async () => {
  const target = {
    expectedAssistantMessageId: "assistant-1",
    humanMessageId: "human-1",
  };
  const live = liveEventStream(
    runEvent("idle", {
      regeneration: { availability: "eligible", target },
    }),
  );
  const originalFetch = globalThis.fetch;
  let regenerateCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
      return jsonResponse(
        { humanMessageId: target.humanMessageId, threadId },
        { status: 202 },
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([
    human(target.humanMessageId, "Question"),
    assistant(target.expectedAssistantMessageId, "Answer"),
  ]);

  try {
    await waitFor(() =>
      assert.equal(harness.actions.regeneration.availability, "eligible"),
    );
    assert.equal(
      await harness.actions.regenerate(
        {
          ...target,
          humanMessageId: "human-other",
        },
        { agentReasoningEffort: "default" },
      ),
      false,
    );
    assert.equal(
      await harness.actions.regenerate(
        {
          ...target,
          expectedAssistantMessageId: "assistant-other",
        },
        { agentReasoningEffort: "default" },
      ),
      false,
    );
    assert.equal(regenerateCalls, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("regenerate rejects an eligible target while another UI command state is busy", async () => {
  const target = {
    expectedAssistantMessageId: null,
    humanMessageId: "human-1",
  };
  const live = liveEventStream(
    runEvent("running", {
      regeneration: { availability: "eligible", target },
    }),
  );
  const originalFetch = globalThis.fetch;
  let regenerateCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([human(target.humanMessageId, "Question")]);

  try {
    await waitFor(() => {
      assert.equal(harness.actions.regeneration.availability, "eligible");
      assert.equal(harness.actions.isBusy, true);
    });
    assert.equal(
      await harness.actions.regenerate(target, {
        agentReasoningEffort: "default",
      }),
      false,
    );
    assert.equal(regenerateCalls, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("regenerate rejects no-thread and backend-ineligible state without a request", async () => {
  const target = {
    expectedAssistantMessageId: null,
    humanMessageId: "human-1",
  };
  const originalFetch = globalThis.fetch;
  let regenerateCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (
      request.method === "POST" &&
      new URL(request.url).pathname.endsWith("/regenerate")
    ) {
      regenerateCalls += 1;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const noThreadHarness = createHarness([], null);

  try {
    assert.equal(
      await noThreadHarness.actions.regenerate(target, {
        agentReasoningEffort: "default",
      }),
      false,
    );
  } finally {
    noThreadHarness.unmount();
    globalThis.fetch = originalFetch;
    noThreadHarness.queryClient.clear();
  }

  const live = liveEventStream(runEvent("idle"));
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const ineligibleHarness = createHarness([
    human(target.humanMessageId, "Question"),
  ]);

  try {
    await waitFor(() =>
      assert.equal(
        ineligibleHarness.actions.regeneration.availability,
        "ineligible",
      ),
    );
    assert.equal(
      await ineligibleHarness.actions.regenerate(target, {
        agentReasoningEffort: "default",
      }),
      false,
    );
    assert.equal(regenerateCalls, 0);
  } finally {
    ineligibleHarness.unmount();
    globalThis.fetch = originalFetch;
    ineligibleHarness.queryClient.clear();
  }
});

test("regenerate surfaces one backend rejection without retrying or changing canonical messages", async (t) => {
  const target = {
    expectedAssistantMessageId: "assistant-1",
    humanMessageId: "human-1",
  };
  const live = liveEventStream(
    runEvent("idle", {
      regeneration: { availability: "eligible", target },
    }),
  );
  const originalFetch = globalThis.fetch;
  let regenerateCalls = 0;
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/regenerate")) {
      regenerateCalls += 1;
      return jsonResponse(
        {
          error: {
            code: "regeneration_target_mismatch",
            message: "Regeneration target is stale.",
            request_id: "req_regenerate_stale",
          },
        },
        { status: 409 },
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const initialMessages = [
    human(target.humanMessageId, "Question"),
    assistant(target.expectedAssistantMessageId, "Answer"),
  ];
  const harness = createHarness(initialMessages);

  try {
    await waitFor(() =>
      assert.equal(harness.actions.regeneration.availability, "eligible"),
    );
    await act(async () => {
      assert.equal(
        await harness.actions.regenerate(target, {
          agentReasoningEffort: "default",
        }),
        false,
      );
    });

    assert.equal(regenerateCalls, 1);
    assert.equal(
      harness.actions.commandError?.message,
      "Regeneration target is stale.",
    );
    assert.equal(harness.actions.isBusy, false);
    assert.deepEqual(harness.actions.canonicalMessages, initialMessages);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("terminal completion remains authoritative while the Stop request is pending", async () => {
  const live = liveEventStream(runEvent("running"));
  const originalFetch = globalThis.fetch;
  let resolveStop!: (response: Response) => void;
  const stopResponse = new Promise<Response>((resolve) => {
    resolveStop = resolve;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "DELETE" && url.pathname.endsWith("/runs/current")) {
      return stopResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([human("human-1", "Question")]);

  try {
    await waitFor(() => assert.equal(harness.actions.canStop, true));
    let stop!: Promise<boolean>;
    act(() => {
      stop = harness.actions.stop();
    });
    await waitFor(() => assert.equal(harness.actions.isStopPending, true));
    act(() => {
      live.emit("thread.messages.changed", runEvent("idle"));
      live.emit("thread.run.idle", runEvent("idle"));
    });
    await waitFor(() => {
      assert.equal(harness.actions.isRunning, false);
      assert.equal(harness.actions.isStopPending, true);
      assert.equal(harness.actions.isBusy, true);
    });
    await act(async () => {
      resolveStop(new Response(null, { status: 204 }));
      assert.equal(await stop, true);
    });
    assert.equal(harness.actions.isStopPending, false);
    assert.equal(harness.actions.isBusy, false);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("accepted submit ends command pending before assistant completion", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  let ensureCalls = 0;
  let startCalls = 0;
  const captured: { runBody?: Record<string, unknown> } = {};
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "PUT") {
      ensureCalls += 1;
      return new Response("Unexpected thread creation", { status: 500 });
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      captured.runBody = (await request.clone().json()) as Record<
        string,
        unknown
      >;
      return jsonResponse(
        { humanMessageId: "human-new", threadId },
        { status: 202 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([]);
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  const invalidations = recordQueryInvalidations(t, harness.queryClient);
  const capture = workspaceCapture();

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-new",
        target: existingSubmissionTarget(),
        text: "Question",
        workspaceCapture: capture,
      });
    });

    assert.equal(outcome.kind, "admitted");
    assert.equal(ensureCalls, 0);
    assert.equal(startCalls, 1);
    assert.deepEqual(captured.runBody?.workspaceState, capture.payload);
    assert.deepEqual(
      invalidationForQueryKey(
        invalidations,
        queryKeys.chatThread(apiUrl, threadId),
      ),
      {
        exact: true,
        queryKey: queryKeys.chatThread(apiUrl, threadId),
      },
    );
    assert.deepEqual(
      invalidationForQueryKey(
        invalidations,
        queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      ),
      {
        queryKey: queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      },
    );
    assert.deepEqual(
      harness.queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, threadId),
      )?.workspaceState,
      threadFixture().workspaceState,
    );
    assert.deepEqual(
      cachedProjectThread(harness.queryClient, "project-1", threadId)
        ?.workspaceState,
      threadFixture().workspaceState,
    );
    assert.equal(harness.actions.isBusy, false);
    assert.equal(harness.actions.isRunning, false);
    assert.equal(harness.actions.liveAssistant, null);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

for (const failureMode of ["synchronous", "rejected"] as const) {
  test(`${failureMode} workspace query invalidation failure is logged without retrying or rejecting an admitted submit`, async (t) => {
    const live = liveEventStream(runEvent("idle"));
    const originalFetch = globalThis.fetch;
    let startCalls = 0;
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/events")) return live.response;
      if (request.method === "POST" && url.pathname.endsWith("/runs")) {
        startCalls += 1;
        return jsonResponse(
          { humanMessageId: "human-new", threadId },
          { status: 202 },
        );
      }
      if (request.method === "GET" && url.pathname.endsWith("/messages")) {
        return jsonResponse([]);
      }
      return new Response("Unexpected request", { status: 500 });
    };
    const harness = createHarness([]);
    const invalidationFailure = new Error(`${failureMode} cache failure`);
    const invalidateQueries = harness.queryClient.invalidateQueries.bind(
      harness.queryClient,
    );
    const logCalls: unknown[][] = [];
    let projectThreadInvalidations = 0;
    t.mock.method(console, "error", (...args: unknown[]) => {
      logCalls.push(args);
    });
    t.mock.method(
      harness.queryClient,
      "invalidateQueries",
      (filters: InvalidationFilters) => {
        if (
          isDeepStrictEqual(
            filters?.queryKey,
            queryKeys.chatThread(apiUrl, threadId),
          )
        ) {
          if (failureMode === "synchronous") {
            throw invalidationFailure;
          }
          return Promise.reject(invalidationFailure);
        }
        if (
          isDeepStrictEqual(
            filters?.queryKey,
            queryKeys.projectThreadsRoot(apiUrl, "project-1"),
          )
        ) {
          projectThreadInvalidations += 1;
        }
        return invalidateQueries(filters);
      },
    );

    try {
      await waitFor(() => assert.equal(harness.actions.isBusy, false));
      let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
      await act(async () => {
        outcome = await harness.actions.submit({
          context,
          humanMessageId: "human-new",
          target: existingSubmissionTarget(),
          text: "Question",
          workspaceCapture: workspaceCapture(),
        });
      });

      assert.equal(outcome.kind, "admitted");
      assert.equal(outcome.error, null);
      assert.equal(startCalls, 1);
      assert.equal(projectThreadInvalidations, 1);
      await waitFor(() =>
        assert.equal(
          logCalls.some(
            ([message]) =>
              message === "Failed to refresh accepted chat workspace",
          ),
          true,
        ),
      );
    } finally {
      harness.unmount();
      globalThis.fetch = originalFetch;
      harness.queryClient.clear();
    }
  });
}

test("ambiguous submit reconciles once by exact human id and never resubmits", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  let startCalls = 0;
  let messageReads = 0;
  const submittedMessageIds: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      const body = (await request.clone().json()) as { message_id: string };
      submittedMessageIds.push(body.message_id);
      throw new TypeError("connection lost");
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse(
        startCalls === 0
          ? []
          : [
              {
                content: "Question",
                created_at: now,
                id: "human-stable",
                metadata_json: null,
                role: "human",
                thread_id: threadId,
                updated_at: now,
              },
            ],
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  const invalidations = recordQueryInvalidations(t, harness.queryClient);
  const capture = workspaceCapture();

  try {
    await waitFor(() => {
      assert.equal(harness.actions.isBusy, false);
      assert.equal(messageReads, 1);
    });
    messageReads = 0;
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-stable",
        target: existingSubmissionTarget(),
        text: "Question",
        workspaceCapture: capture,
      });
    });
    assert.equal(outcome.kind, "admitted");
    assert.equal(outcome.error, null);
    assert.equal(startCalls, 1);
    assert.equal(messageReads, 1);
    assert.deepEqual(submittedMessageIds, ["human-stable"]);
    assert.deepEqual(
      invalidationForQueryKey(
        invalidations,
        queryKeys.chatThread(apiUrl, threadId),
      ),
      {
        exact: true,
        queryKey: queryKeys.chatThread(apiUrl, threadId),
      },
    );
    assert.deepEqual(
      invalidationForQueryKey(
        invalidations,
        queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      ),
      {
        queryKey: queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      },
    );
    assert.deepEqual(
      harness.queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, threadId))
        ?.map((message) => message.id),
      ["human-stable"],
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("500 submit with the exact canonical human refreshes every API-scoped selection anchor query", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  const firstAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-1");
  const secondAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-2");
  const otherApiAnchorKey = queryKeys.documentChatAnchors(
    "http://other-api.test",
    "document-1",
  );
  const pluralContext = {
    ...contextWithSelection("document-1"),
    selections: [
      ...contextWithSelection("document-1").selections,
      ...contextWithSelection("document-2").selections,
    ],
  };
  let startCalls = 0;
  let messageReads = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      startCalls += 1;
      return jsonResponse(
        { detail: "upstream response lost" },
        { status: 500 },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse(
        startCalls === 0
          ? []
          : [
              {
                content: "Question",
                created_at: now,
                id: "human-stable",
                metadata_json: {
                  selections: pluralContext.selections,
                },
                role: "human",
                thread_id: threadId,
                updated_at: now,
              },
            ],
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  harness.queryClient.setQueryData(firstAnchorKey, []);
  harness.queryClient.setQueryData(secondAnchorKey, []);
  harness.queryClient.setQueryData(otherApiAnchorKey, []);
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => {
      assert.equal(harness.actions.isBusy, false);
      assert.equal(messageReads, 1);
    });
    messageReads = 0;
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context: pluralContext,
        humanMessageId: "human-stable",
        target: existingSubmissionTarget(),
        text: "Question",
        workspaceCapture: workspaceCapture(),
      });
    });
    assert.equal(outcome.kind, "admitted");
    assert.equal(outcome.error, null);
    assert.equal(startCalls, 1);
    assert.equal(messageReads, 1);
    assert.equal(
      harness.queryClient.getQueryState(firstAnchorKey)?.isInvalidated,
      true,
    );
    assert.equal(
      harness.queryClient.getQueryState(secondAnchorKey)?.isInvalidated,
      true,
    );
    assert.equal(
      harness.queryClient.getQueryState(otherApiAnchorKey)?.isInvalidated,
      false,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("route-scoped command pending does not leak or let stale completion clear newer pending", async (t) => {
  const secondThreadId = "thread-2";
  const firstLive = liveEventStream(runEvent("idle"));
  const secondLive = liveEventStream(
    runEvent("idle", { threadId: secondThreadId }),
  );
  const originalFetch = globalThis.fetch;
  let resolveFirst!: (response: Response) => void;
  let resolveSecondEnsure!: (response: Response) => void;
  let markFirstStarted!: () => void;
  let markSecondEnsureStarted!: () => void;
  const firstResponse = new Promise<Response>((resolve) => {
    resolveFirst = resolve;
  });
  const secondEnsureResponse = new Promise<Response>((resolve) => {
    resolveSecondEnsure = resolve;
  });
  const firstStarted = new Promise<void>((resolve) => {
    markFirstStarted = resolve;
  });
  const secondEnsureStarted = new Promise<void>((resolve) => {
    markSecondEnsureStarted = resolve;
  });
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) {
      return url.pathname.includes(secondThreadId)
        ? secondLive.response
        : firstLive.response;
    }
    if (request.method === "PUT" && url.pathname.includes(secondThreadId)) {
      markSecondEnsureStarted();
      return secondEnsureResponse;
    }
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      if (url.pathname.includes(secondThreadId)) {
        return jsonResponse(
          { humanMessageId: "human-second", threadId: secondThreadId },
          { status: 202 },
        );
      }
      markFirstStarted();
      return firstResponse;
    }
    if (request.method === "GET") return jsonResponse([]);
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    const firstActions = harness.actions;
    let firstSubmission!: Promise<Awaited<ReturnType<ChatActions["submit"]>>>;
    act(() => {
      firstSubmission = firstActions.submit({
        context,
        humanMessageId: "human-first",
        target: existingSubmissionTarget(),
        text: "First question",
        workspaceCapture: workspaceCapture(),
      });
    });
    await firstStarted;
    await waitFor(() => assert.equal(harness.actions.isBusy, true));

    harness.replaceRoute(
      new URLSearchParams({
        apiUrl,
        projectId: "project-2",
      }),
    );
    await waitFor(() => assert.equal(harness.actions.isBusy, false));

    let secondSubmission!: Promise<Awaited<ReturnType<ChatActions["submit"]>>>;
    act(() => {
      secondSubmission = harness.actions.submit({
        context,
        humanMessageId: "human-second",
        target: newSubmissionTarget(secondThreadId, "project-2"),
        text: "Second question",
        workspaceCapture: workspaceCapture(null, "project-2"),
      });
    });
    await secondEnsureStarted;
    await waitFor(() => assert.equal(harness.actions.isBusy, true));

    await act(async () => {
      resolveFirst(
        jsonResponse(
          {
            error: {
              code: "chat_request_invalid",
              message: "Invalid request.",
              request_id: "req_stale_rejection",
            },
          },
          { status: 422 },
        ),
      );
      assert.equal((await firstSubmission).kind, "definitive-rejection");
    });
    assert.equal(harness.searchParams.get("projectId"), "project-2");
    assert.equal(harness.searchParams.get("threadId"), null);
    assert.equal(harness.actions.isBusy, true);

    await act(async () => {
      resolveSecondEnsure(
        jsonResponse(threadFixture(secondThreadId, "project-2")),
      );
      assert.equal((await secondSubmission).kind, "admitted");
    });
    assert.equal(harness.actions.isBusy, false);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("definitive pre-admission rejection is classified without reconciliation", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  let messageReads = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/runs")) {
      return jsonResponse(
        { detail: "invalid request" },
        { status: 422, statusText: "Unprocessable Content" },
      );
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      messageReads += 1;
      return jsonResponse([]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([]);
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => {
      assert.equal(harness.actions.isBusy, false);
      assert.equal(messageReads, 1);
    });
    messageReads = 0;
    let outcome!: Awaited<ReturnType<ChatActions["submit"]>>;
    await act(async () => {
      outcome = await harness.actions.submit({
        context,
        humanMessageId: "human-rejected",
        target: existingSubmissionTarget(),
        text: "Question",
        workspaceCapture: workspaceCapture(),
      });
    });
    assert.equal(outcome.kind, "definitive-rejection");
    assert.equal(messageReads, 0);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("rejected edit releases pending state without changing canonical or accepted-edit caches", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  const oldAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-old");
  const newAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-new");
  const originalSelections = contextWithSelection("document-old").selections;
  const replacementSelections = contextWithSelection("document-new").selections;
  let editCalls = 0;
  let resolveEdit!: (response: Response) => void;
  const editResponse = new Promise<Response>((resolve) => {
    resolveEdit = resolve;
  });
  const captured: { editBody?: Record<string, unknown> } = {};
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/edit")) {
      editCalls += 1;
      captured.editBody = (await request.clone().json()) as Record<
        string,
        unknown
      >;
      return editResponse;
    }
    if (request.method === "GET" && url.pathname.endsWith("/messages")) {
      return jsonResponse([
        {
          content: "Question",
          created_at: now,
          id: "human-1",
          metadata_json: { selections: originalSelections },
          role: "human",
          thread_id: threadId,
          updated_at: now,
        },
        {
          content: "Answer",
          created_at: now,
          id: "assistant-1",
          metadata_json: null,
          role: "ai",
          thread_id: threadId,
          updated_at: now,
        },
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const existingHuman: Message = {
    ...human("human-1", "Question"),
    metadata: {
      selections: originalSelections,
    },
  };
  const initialMessages = [existingHuman, assistant("assistant-1", "Answer")];
  const harness = createHarness(initialMessages);
  const invalidations = recordQueryInvalidations(t, harness.queryClient);
  const oldAnchors = [{ marker: "old-anchor" }];
  const newAnchors = [{ marker: "new-anchor" }];
  harness.queryClient.setQueryData(oldAnchorKey, oldAnchors);
  harness.queryClient.setQueryData(newAnchorKey, newAnchors);
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => {
      assert.equal(harness.actions.isBusy, false);
      assert.equal(
        harness.queryClient.getQueryState(
          queryKeys.threadMessages(apiUrl, threadId),
        )?.fetchStatus,
        "idle",
      );
      assert.equal(
        harness.actions.canonicalMessages[0]?.metadata?.backend_message_id,
        "human-1",
      );
    });
    const expectedCanonical = structuredClone(
      harness.actions.canonicalMessages,
    );
    let edit!: Promise<boolean>;
    act(() => {
      edit = harness.actions.edit(
        "human-1",
        "Edited question",
        context,
        workspaceCapture(),
        {
          selectionsMutation: {
            kind: "replace",
            selections: replacementSelections,
          },
        },
      );
    });
    await waitFor(() => assert.equal(harness.actions.isBusy, true));

    await act(async () => {
      resolveEdit(
        jsonResponse(
          {
            error: {
              code: "chat_edit_rejected",
              message: "The edited message cannot be accepted.",
              request_id: "req_edit_rejected",
            },
          },
          { status: 422 },
        ),
      );
      assert.equal(await edit, false);
    });

    assert.equal(editCalls, 1);
    assert.deepEqual(captured.editBody?.selections, replacementSelections);
    assert.equal(harness.actions.isBusy, false);
    const commandError = harness.actions.commandError;
    assert.ok(commandError instanceof ApiError);
    assert.equal(
      commandError.message,
      "The edited message cannot be accepted.",
    );
    assert.equal(commandError.code, "chat_edit_rejected");
    assert.equal(commandError.status, 422);
    assert.deepEqual(harness.actions.canonicalMessages, expectedCanonical);
    assert.deepEqual(
      harness.queryClient.getQueryData(
        queryKeys.threadMessages(apiUrl, threadId),
      ),
      expectedCanonical,
    );
    assert.equal(
      invalidationForQueryKey(
        invalidations,
        queryKeys.chatThread(apiUrl, threadId),
      ),
      undefined,
    );
    assert.equal(
      invalidationForQueryKey(
        invalidations,
        queryKeys.projectThreadsRoot(apiUrl, "project-1"),
      ),
      undefined,
    );
    assert.equal(
      invalidationForQueryKey(
        invalidations,
        queryKeys.documentChatAnchorsRoot(apiUrl),
      ),
      undefined,
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(oldAnchorKey),
      oldAnchors,
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(newAnchorKey),
      newAnchors,
    );
    assert.equal(
      harness.queryClient.getQueryState(oldAnchorKey)?.isInvalidated,
      false,
    );
    assert.equal(
      harness.queryClient.getQueryState(newAnchorKey)?.isInvalidated,
      false,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

for (const selectionsMutation of [
  {
    kind: "replace",
    selections: contextWithSelection("document-new").selections,
  },
  { kind: "clear" },
] as const) {
  test(`successful edit ${selectionsMutation.kind} refreshes anchors only after canonical messages change`, async (t) => {
    const live = liveEventStream(runEvent("idle"));
    const originalFetch = globalThis.fetch;
    const oldAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-old");
    const newAnchorKey = queryKeys.documentChatAnchors(apiUrl, "document-new");
    let editCalls = 0;
    const captured: { editBody?: Record<string, unknown> } = {};
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (url.pathname.endsWith("/events")) return live.response;
      if (request.method === "POST" && url.pathname.endsWith("/edit")) {
        editCalls += 1;
        captured.editBody = (await request.clone().json()) as Record<
          string,
          unknown
        >;
        return jsonResponse(
          { humanMessageId: "human-1", threadId },
          { status: 202 },
        );
      }
      if (request.method === "GET" && url.pathname.endsWith("/messages")) {
        return jsonResponse([]);
      }
      return new Response("Unexpected request", { status: 500 });
    };
    const existingHuman: Message = {
      ...human("human-1", "Question"),
      metadata: {
        selections: contextWithSelection("document-old").selections,
      },
    };
    const harness = createHarness([
      existingHuman,
      assistant("assistant-1", "Answer"),
    ]);
    const invalidations = recordQueryInvalidations(t, harness.queryClient);
    harness.queryClient.setQueryData(oldAnchorKey, []);
    harness.queryClient.setQueryData(newAnchorKey, []);
    const capture = workspaceCapture();

    try {
      await waitFor(() => assert.equal(harness.actions.isBusy, false));
      await act(async () => {
        assert.equal(
          await harness.actions.edit(
            "human-1",
            "Edited question",
            context,
            capture,
            { selectionsMutation },
          ),
          true,
        );
      });
      assert.equal(editCalls, 1);
      assert.deepEqual(captured.editBody?.workspaceState, capture.payload);
      assert.deepEqual(
        invalidationForQueryKey(
          invalidations,
          queryKeys.chatThread(apiUrl, threadId),
        ),
        {
          exact: true,
          queryKey: queryKeys.chatThread(apiUrl, threadId),
        },
      );
      assert.deepEqual(
        invalidationForQueryKey(
          invalidations,
          queryKeys.projectThreadsRoot(apiUrl, "project-1"),
        ),
        {
          queryKey: queryKeys.projectThreadsRoot(apiUrl, "project-1"),
        },
      );
      assert.equal(
        harness.queryClient.getQueryState(oldAnchorKey)?.isInvalidated,
        false,
      );
      assert.equal(
        harness.queryClient.getQueryState(newAnchorKey)?.isInvalidated,
        false,
      );

      act(() => live.emit("thread.messages.changed", runEvent("idle")));
      await waitFor(() => {
        assert.equal(
          harness.queryClient.getQueryState(oldAnchorKey)?.isInvalidated,
          true,
        );
        assert.equal(
          harness.queryClient.getQueryState(newAnchorKey)?.isInvalidated,
          true,
        );
      });
    } finally {
      harness.unmount();
      globalThis.fetch = originalFetch;
      harness.queryClient.clear();
    }
  });
}

test("fork accepts canonical assistants only", async () => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  let forkCalls = 0;
  let forkBody: Record<string, unknown> | null = null;
  const capture = workspaceCapture();
  const forkedThread = {
    ...threadFixture(),
    id: "thread-fork",
    workspaceState: { ...capture.payload, schemaVersion: 1 },
  };
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST" && url.pathname.endsWith("/fork")) {
      forkCalls += 1;
      forkBody = (await request.clone().json()) as Record<string, unknown>;
      return jsonResponse(forkedThread);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([
    human("human-1", "Question"),
    assistant("assistant-1", "Answer"),
  ]);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    assert.equal(
      await harness.actions.fork("assistant-live", workspaceCapture()),
      false,
    );
    await act(async () => {
      assert.equal(await harness.actions.fork("assistant-1", capture), true);
    });
    assert.equal(forkCalls, 1);
    assert.deepEqual(forkBody, { workspaceState: capture.payload });
    assert.deepEqual(
      harness.queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-fork"),
      ),
      forkedThread,
    );
    assert.deepEqual(
      cachedProjectThread(harness.queryClient, "project-1", "thread-fork"),
      forkedThread,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("edit and fork reject stale workspace capture scopes before mutation", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  let commandCalls = 0;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    if (request.method === "POST") commandCalls += 1;
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([
    human("human-1", "Question"),
    assistant("assistant-1", "Answer"),
  ]);
  const staleCapture = workspaceCapture("thread-replaced");
  t.mock.method(console, "error", () => undefined);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    await act(async () => {
      assert.equal(
        await harness.actions.edit(
          "human-1",
          "Edited question",
          context,
          staleCapture,
        ),
        false,
      );
      assert.equal(
        await harness.actions.fork("assistant-1", staleCapture),
        false,
      );
    });
    assert.equal(commandCalls, 0);
    assert.match(
      harness.actions.commandError?.message ?? "",
      /visible PDF workspace changed/i,
    );
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});

test("active-run Fork conflict reports stop-first without orchestration", async (t) => {
  const live = liveEventStream(runEvent("idle"));
  const originalFetch = globalThis.fetch;
  const methods: string[] = [];
  t.mock.method(console, "error", () => undefined);
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (url.pathname.endsWith("/events")) return live.response;
    methods.push(request.method);
    if (request.method === "POST" && url.pathname.endsWith("/fork")) {
      return jsonResponse(
        {
          error: {
            code: "chat_turn_conflict",
            message: "Thread is busy.",
            request_id: "req_fork_conflict",
          },
        },
        { status: 409 },
      );
    }
    return new Response("Unexpected request", { status: 500 });
  };
  const harness = createHarness([
    human("human-1", "Question"),
    assistant("assistant-1", "Answer"),
  ]);

  try {
    await waitFor(() => assert.equal(harness.actions.isBusy, false));
    await act(async () => {
      assert.equal(
        await harness.actions.fork("assistant-1", workspaceCapture()),
        false,
      );
    });
    assert.equal(
      harness.actions.commandError?.message,
      "Stop generation before forking this conversation.",
    );
    assert.equal(methods.filter((method) => method === "POST").length, 1);
    assert.equal(methods.includes("DELETE"), false);
  } finally {
    harness.unmount();
    globalThis.fetch = originalFetch;
    harness.queryClient.clear();
  }
});
