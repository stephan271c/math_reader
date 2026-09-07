import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { act, createRef, useState } from "react";

import type {
  ChatContextReadRoot,
  ChatContextSnapshot,
  ModelContextRead,
} from "@/lib/api-client/types.gen";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThreadPresentation } from "@/sections/chat/runtime/chat-thread-presentation";
import { ChatContextDetails, ChatContextIndicator } from "./chat-context";
import {
  abbreviatedTokenCount,
  useChatContextQuery,
  type ChatContextQueryState,
} from "./chat-context-query";

const apiUrl = "http://backend.test";

function snapshot(
  overrides: Partial<ChatContextSnapshot> = {},
): ChatContextSnapshot {
  return {
    accounting_provenance: "authoritative",
    breakdown: {
      input_tokens: 40_000,
      reasoning_tokens: 10_000,
      tool_call_tokens: 9_000,
      output_tokens: 10_000,
    },
    breakdown_provenance: "estimated",
    cached_input_tokens: null,
    canonical_revision: 2,
    compaction_threshold_source: "default",
    context_limit_tokens: 258_000,
    effective_compaction_threshold_tokens: 232_000,
    last_compaction: null,
    provider_slug: "openai",
    remaining_tokens: 189_000,
    remote_model_id: "gpt-context",
    status: "available",
    thread_id: "11111111-1111-4111-8111-111111111111",
    updated_at: "2026-08-29T12:00:00Z",
    used_tokens: 69_000,
    ...overrides,
  };
}

function contextQuery(
  data: ChatContextReadRoot | undefined,
  overrides: Partial<ChatContextQueryState> = {},
): ChatContextQueryState {
  return {
    data,
    error: false,
    fetching: false,
    loading: false,
    ...overrides,
  };
}

function presentation(
  overrides: Partial<ChatThreadPresentation> = {},
): ChatThreadPresentation {
  const route = {
    providerSlug: "openai",
    remoteModelId: "gpt-context",
  };
  return {
    activity: "idle",
    canonicalRevision: 2,
    canonicalThreadId: canonicalThreadId(
      "11111111-1111-4111-8111-111111111111",
    ),
    hasAcceptedHumanMessage: true,
    hasMoreOlderMessages: false,
    isLoadingOlderMessages: false,
    loadOlderMessages: async () => undefined,
    modelSelection: {
      error: false,
      isLoading: false,
      isLocked: false,
      options: [],
      refetch: async () => undefined,
      reasoningEffort: null,
      select: () => undefined,
      selectReasoningEffort: () => undefined,
      selected: {
        available: true,
        concreteRoute: route,
        key: "openai/gpt-context",
        modelName: "GPT Context",
        providerName: "OpenAI",
        providerSlug: "openai",
        reasoningControl: null,
        route,
      },
    },
    observationConnection: "connected",
    streamConnection: "connected",
    ...overrides,
  };
}

function queryClient() {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

test("ring is absent until context usage is available", async () => {
  const props = {
    modelLabel: "OpenAI / GPT Context",
    onOpen: () => undefined,
    query: contextQuery(undefined, { loading: true }),
  };
  const view = render(<ChatContextIndicator {...props} visible={false} />);
  assert.equal(view.queryAllByRole("button").length, 0);

  view.rerender(<ChatContextIndicator {...props} visible />);
  assert.equal(view.queryAllByRole("button").length, 0);

  view.rerender(
    <ChatContextIndicator
      {...props}
      query={contextQuery(snapshot())}
      visible
    />,
  );
  assert.ok(view.getByRole("button", { name: /69,000 of 258,000/i }));
  await act(async () => view.unmount());
});

test("ring clamps only its arc and exposes exact facts in a three-line hover card", async () => {
  const user = userEvent.setup();
  const overflow = snapshot({
    context_limit_tokens: 50_000,
    remaining_tokens: -19_000,
  });
  const view = render(
    <ChatContextIndicator
      modelLabel="OpenAI / GPT Context"
      onOpen={() => undefined}
      query={contextQuery(overflow)}
      visible
    />,
  );
  const button = view.getByRole("button", { name: /69,000 of 50,000/ });
  assert.match(button.getAttribute("aria-label") ?? "", /138% used, -38% left/);
  assert.match(
    button.getAttribute("aria-label") ?? "",
    /context limit exceeded/,
  );
  assert.equal(
    button.querySelector("svg")?.getAttribute("data-drawn-percent"),
    "100",
  );

  await user.hover(button);
  const tooltip = await view.findByRole("tooltip");
  assert.deepEqual(
    within(tooltip)
      .getAllByText(/.+/)
      .map((line) => line.textContent),
    ["Context window", "138% used (-38% left)", "69k / 50k tokens used"],
  );
  assert.equal(within(tooltip).queryByText(/threshold/i), null);
  assert.equal(abbreviatedTokenCount(1_250_000), "1.3m");
  await user.unhover(button);
  await act(async () => {
    button.blur();
    view.unmount();
  });
});

test("ring is absent when context usage is unavailable or failed", () => {
  const unavailable: ChatContextReadRoot = {
    canonical_revision: 2,
    provider_slug: "openai",
    reason: "accounting_unavailable",
    remote_model_id: "gpt-context",
    status: "unavailable",
    thread_id: "11111111-1111-4111-8111-111111111111",
  };
  const view = render(
    <ChatContextIndicator
      modelLabel="OpenAI / GPT Context"
      onOpen={() => undefined}
      query={contextQuery(unavailable)}
      visible
    />,
  );
  assert.equal(view.queryAllByRole("button").length, 0);

  view.rerender(
    <ChatContextIndicator
      modelLabel="OpenAI / GPT Context"
      onOpen={() => undefined}
      query={contextQuery(undefined, { error: true })}
      visible
    />,
  );
  assert.equal(view.queryAllByRole("button").length, 0);
});

test("click and keyboard activation open details while Back restores indicator focus", async () => {
  const user = userEvent.setup();
  const ref = createRef<HTMLButtonElement>();
  let continueStream: () => void = () => undefined;
  function Harness() {
    const [open, setOpen] = useState(false);
    const [streamChunks, setStreamChunks] = useState(1);
    continueStream = () => setStreamChunks((count) => count + 1);
    return (
      <>
        <div hidden={open}>
          <ChatContextIndicator
            ref={ref}
            modelLabel="OpenAI / GPT Context"
            onOpen={() => setOpen(true)}
            query={contextQuery(snapshot())}
            visible
          />
          <output aria-label="Stream chunks">{streamChunks}</output>
        </div>
        {open ? (
          <ChatContextDetails
            apiUrl={apiUrl}
            modelLabel="OpenAI / GPT Context"
            onBack={() => {
              setOpen(false);
              requestAnimationFrame(() => ref.current?.focus());
            }}
            presentation={presentation()}
            query={contextQuery(snapshot())}
          />
        ) : null}
      </>
    );
  }
  globalThis.fetch = async () => Response.json(modelContext());
  const view = render(
    <QueryClientProvider client={queryClient()}>
      <Harness />
    </QueryClientProvider>,
  );
  const indicator = view.getByRole("button", { name: /Open context details/ });
  await act(async () => indicator.focus());
  await user.keyboard("[Enter]");
  assert.ok(view.getByRole("heading", { name: "Context details" }));
  assert.match(view.getByText("69,000 / 258,000").textContent ?? "", /69,000/);
  act(() => continueStream());
  act(() => indicator.blur());
  await user.click(view.getByRole("button", { name: "Back to chat" }));
  await waitFor(() => assert.equal(document.activeElement, indicator));
  assert.equal(
    view.getByRole("status", { name: "Stream chunks" }).textContent,
    "2",
  );

  await user.keyboard("[Space]");
  assert.ok(view.getByRole("heading", { name: "Context details" }));
  act(() => indicator.blur());
  act(() => view.unmount());
});

test("successful compaction replaces ring usage without a details status block", () => {
  globalThis.fetch = async () => Response.json(modelContext());
  const view = render(
    <ChatContextIndicator
      modelLabel="OpenAI / GPT Context"
      onOpen={() => undefined}
      query={contextQuery(snapshot())}
      visible
    />,
  );
  assert.match(
    view.getByRole("button").getAttribute("aria-label") ?? "",
    /69,000/,
  );

  const compacted = snapshot({
    breakdown: {
      input_tokens: 20_000,
      reasoning_tokens: 2_000,
      tool_call_tokens: 3_000,
      output_tokens: 5_000,
    },
    last_compaction: {
      after_tokens: 30_000,
      before_tokens: 69_000,
      updated_at: "2026-08-29T13:00:00Z",
    },
    remaining_tokens: 228_000,
    used_tokens: 30_000,
  });
  view.rerender(
    <ChatContextIndicator
      modelLabel="OpenAI / GPT Context"
      onOpen={() => undefined}
      query={contextQuery(compacted)}
      visible
    />,
  );
  assert.match(
    view.getByRole("button").getAttribute("aria-label") ?? "",
    /30,000/,
  );

  const details = render(
    <QueryClientProvider client={queryClient()}>
      <ChatContextDetails
        apiUrl={apiUrl}
        modelLabel="OpenAI / GPT Context"
        onBack={() => undefined}
        presentation={presentation()}
        query={contextQuery(compacted)}
      />
    </QueryClientProvider>,
  );
  assert.equal(
    details.queryByRole("heading", { name: "Compaction status" }),
    null,
  );
  assert.equal(details.queryByText(/Last successful compaction/i), null);
});

function modelContext(
  overrides: Partial<ModelContextRead> = {},
): ModelContextRead {
  return {
    compaction_threshold_source: "default",
    compaction_threshold_tokens_override: null,
    context_limit_tokens: 258_000,
    effective_compaction_threshold_tokens: 232_000,
    provider_slug: "openai",
    remote_model_id: "gpt-context",
    status: "available",
    ...overrides,
  };
}

test("details render the backend partition and save, warn, roll back, and reset model-scoped thresholds", async () => {
  const requests: Array<{ body: unknown; method: string; url: string }> = [];
  let failNextPatch = false;
  let current = modelContext();
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = request.url;
    const method = request.method;
    const body = method === "PATCH" ? await request.clone().json() : null;
    requests.push({ body, method, url });
    if (method === "PATCH") {
      if (failNextPatch) {
        failNextPatch = false;
        return Response.json({ detail: "failed" }, { status: 500 });
      }
      const override = (
        body as { compaction_threshold_tokens_override: number | null }
      ).compaction_threshold_tokens_override;
      current = modelContext({
        compaction_threshold_source: override === null ? "default" : "override",
        compaction_threshold_tokens_override: override,
        effective_compaction_threshold_tokens: override ?? 232_000,
      });
    }
    return Response.json(current);
  };
  const estimated = snapshot({
    accounting_provenance: "estimated",
    breakdown: {
      input_tokens: 50_000,
      reasoning_tokens: 10_000,
      tool_call_tokens: 5_000,
      output_tokens: 4_000,
    },
  });
  const view = render(
    <QueryClientProvider client={queryClient()}>
      <ChatContextDetails
        apiUrl={apiUrl}
        modelLabel="OpenAI / GPT Context"
        onBack={() => undefined}
        presentation={presentation()}
        query={contextQuery(estimated)}
      />
    </QueryClientProvider>,
  );
  assert.ok(view.getByText(/Estimated usage/));
  assert.equal(view.queryByText(/Estimated breakdown/), null);
  const breakdownSection = view.getByRole("heading", {
    name: "Active context breakdown",
  }).parentElement!;
  const displayed = ["Input", "Reasoning", "Tool calls", "Output"].map(
    (label) =>
      Number(
        within(breakdownSection)
          .getByText(label)
          .parentElement?.querySelector("dd")
          ?.textContent?.replaceAll(",", ""),
      ),
  );
  assert.equal(
    displayed.reduce((sum, value) => sum + value, 0),
    69_000,
  );

  const slider = await view.findByRole("slider", {
    name: "Threshold slider",
  });
  await waitFor(() =>
    assert.equal((slider as HTMLInputElement).disabled, false),
  );
  assert.equal((slider as HTMLInputElement).value, "232000");
  assert.equal(
    view.queryByRole("spinbutton", { name: "Exact threshold in tokens" }),
    null,
  );
  fireEvent.change(slider, { target: { value: "240000" } });
  fireEvent.pointerUp(slider);
  await waitFor(() =>
    assert.ok(
      requests.some(
        (request) =>
          request.method === "PATCH" &&
          (request.body as { compaction_threshold_tokens_override: number })
            .compaction_threshold_tokens_override === 240_000,
      ),
    ),
  );
  assert.ok(await view.findByText(/Above 90%/));
  assert.equal((slider as HTMLInputElement).getAttribute("max"), "258000");

  failNextPatch = true;
  fireEvent.change(slider, { target: { value: "200000" } });
  fireEvent.pointerUp(slider);
  await waitFor(() =>
    assert.equal((slider as HTMLInputElement).value, "240000"),
  );

  await userEvent
    .setup()
    .click(view.getByRole("button", { name: /Reset to default/ }));
  await waitFor(() =>
    assert.ok(
      requests.some(
        (request) =>
          request.method === "PATCH" &&
          (request.body as { compaction_threshold_tokens_override: null })
            .compaction_threshold_tokens_override === null,
      ),
    ),
  );
  await waitFor(() =>
    assert.equal((slider as HTMLInputElement).value, "232000"),
  );
});

test("context query retires stale model data when concrete identity switches", async (t) => {
  const responses = new Map([
    ["gpt-context", snapshot()],
    [
      "other-model",
      snapshot({
        context_limit_tokens: 1_000_000,
        provider_slug: "other-provider",
        remote_model_id: "other-model",
      }),
    ],
  ]);
  let releaseSecond: (() => void) | undefined;
  globalThis.fetch = async (input) => {
    const request = input instanceof Request ? input : new Request(input);
    const url = new URL(request.url);
    const model = url.searchParams.get("remoteModelId")!;
    if (model === "other-model") {
      await new Promise<void>((resolve) => {
        releaseSecond = resolve;
      });
    }
    return Response.json(responses.get(model));
  };
  function Harness({ value }: { value: ChatThreadPresentation }) {
    const query = useChatContextQuery(apiUrl, value);
    return (
      <output>
        {query.data?.status === "available"
          ? query.data.context_limit_tokens
          : "loading"}
      </output>
    );
  }
  const client = queryClient();
  const view = render(
    <QueryClientProvider client={client}>
      <Harness value={presentation()} />
    </QueryClientProvider>,
  );
  t.after(async () => {
    await act(async () => {
      releaseSecond?.();
      view.unmount();
      client.clear();
    });
  });
  await view.findByText("258000");
  const switched = presentation({
    modelSelection: {
      ...presentation().modelSelection,
      selected: {
        ...presentation().modelSelection.selected!,
        concreteRoute: {
          providerSlug: "other-provider",
          remoteModelId: "other-model",
        },
        key: "other-model",
        modelName: "Other model",
        providerName: "Other provider",
        providerSlug: "other-provider",
        route: {
          providerSlug: "other-provider",
          remoteModelId: "other-model",
        },
      },
    },
  });
  view.rerender(
    <QueryClientProvider client={client}>
      <Harness value={switched} />
    </QueryClientProvider>,
  );
  assert.equal(view.getByText("loading").textContent, "loading");
  assert.equal(view.queryByText("258000"), null);
  await waitFor(() => assert.ok(releaseSecond));
  await act(async () => releaseSecond!());
  await view.findByText("1000000");
});

test("context query rejects a malformed accounting partition", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json(
      snapshot({
        breakdown: {
          input_tokens: 1,
          reasoning_tokens: 2,
          tool_call_tokens: 3,
          output_tokens: 4,
        },
      }),
    );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  function Harness() {
    const query = useChatContextQuery(apiUrl, presentation());
    return (
      <output>
        {query.error ? "error" : (query.data?.status ?? "loading")}
      </output>
    );
  }
  const view = render(
    <QueryClientProvider client={queryClient()}>
      <Harness />
    </QueryClientProvider>,
  );

  await view.findByText("error");
  assert.equal(view.queryByText("available"), null);
});

test("running context query does not poll the full checkpoint", async (t) => {
  const originalFetch = globalThis.fetch;
  let requestCount = 0;
  globalThis.fetch = async () => {
    requestCount += 1;
    return Response.json(snapshot());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  function Harness() {
    const query = useChatContextQuery(
      apiUrl,
      presentation({ activity: "running" }),
    );
    return <output>{query.data?.status ?? "loading"}</output>;
  }
  const view = render(
    <QueryClientProvider client={queryClient()}>
      <Harness />
    </QueryClientProvider>,
  );

  await view.findByText("available");
  await new Promise((resolve) => setTimeout(resolve, 1_100));
  assert.equal(requestCount, 1);
});
