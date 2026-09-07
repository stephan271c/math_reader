import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ExternalSourceSettingResponse } from "@/lib/api-client/types.gen";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";
import { ExternalSourceSettingsPanel } from "./external-source-settings-panel";

const apiUrl = "http://external-source-settings.test";

function settings(): ExternalSourceSettingResponse[] {
  return [
    {
      source: "nlab",
      enabled: true,
    },
    {
      source: "stacks",
      enabled: true,
    },
    {
      source: "arxiv",
      enabled: true,
    },
    {
      source: "wikipedia",
      enabled: false,
    },
  ];
}

function renderPanel() {
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  return render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(ExternalSourceSettingsPanel, { apiUrl }),
    ),
  );
}

function deferredResponse() {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

test("renders canonical defaults with accessible selected and muted cards", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => Response.json(settings());
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const view = renderPanel();
  const nlab = await view.findByRole("switch", { name: /^nLab/ });
  const wikipedia = view.getByRole("switch", { name: /^Wikipedia/ });

  assert.equal(nlab.getAttribute("aria-checked"), "true");
  assert.equal(wikipedia.getAttribute("aria-checked"), "false");
  assert.match(nlab.className, /bg-brand\/10/);
  assert.match(wikipedia.className, /bg-muted\/25/);
  assert.ok(view.getByText(/live arXiv research tools/));
  assert.ok(view.getByText(/does not disable Add document from arXiv/));
  assert.equal(
    view.getAllByText(/background synchronization when Math Reader starts/)
      .length,
    3,
  );
  assert.equal(view.queryByText(/weekly background synchronization/), null);
});

test("keyboard toggles use the committed server response", async (t) => {
  const originalFetch = globalThis.fetch;
  const bodies: unknown[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") return Response.json(settings());
    const body = (await request.json()) as { enabled: boolean };
    bodies.push(body);
    return Response.json({
      ...settings()[3],
      enabled: body.enabled,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderPanel();
  const wikipedia = await view.findByRole("switch", { name: /^Wikipedia/ });
  wikipedia.focus();
  await user.keyboard(" ");

  await waitFor(() => {
    assert.equal(wikipedia.getAttribute("aria-checked"), "true");
  });
  assert.deepEqual(bodies, [{ enabled: true }]);
});

test("only the pending card is locked and a failed mutation rolls it back", async (t) => {
  const originalFetch = globalThis.fetch;
  const pendingNlab = deferredResponse();
  t.after(() =>
    pendingNlab.resolve(
      Response.json(
        { error: { message: "Could not save nLab." } },
        { status: 500 },
      ),
    ),
  );
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") return Response.json(settings());
    if (request.url.endsWith("/nlab")) return pendingNlab.promise;
    const source = request.url.split("/").at(-1) as "stacks";
    return Response.json({
      ...settings().find((setting) => setting.source === source)!,
      enabled: false,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const view = renderPanel();
  const nlab = await view.findByRole("switch", { name: /^nLab/ });
  const stacks = view.getByRole("switch", { name: /^Stacks Project/ });

  await user.click(nlab);
  assert.equal((nlab as HTMLButtonElement).disabled, true);
  assert.equal(nlab.getAttribute("aria-checked"), "false");
  assert.equal((stacks as HTMLButtonElement).disabled, false);
  await user.click(stacks);
  await waitFor(() =>
    assert.equal(stacks.getAttribute("aria-checked"), "false"),
  );

  pendingNlab.resolve(
    Response.json(
      { error: { message: "Could not save nLab." } },
      { status: 500 },
    ),
  );
  assert.match(
    (await view.findByRole("alert")).textContent ?? "",
    /Could not save nLab\./,
  );
  assert.equal(nlab.getAttribute("aria-checked"), "true");
  assert.equal((nlab as HTMLButtonElement).disabled, false);
  assert.equal(stacks.getAttribute("aria-checked"), "false");
});

test("successful mutation invalidates active chat context projections", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") return Response.json(settings());
    return Response.json({ ...settings()[3], enabled: true });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let contextReads = 0;
  const contextKey = queryKeys.threadContext(
    canonicalThreadId("11111111-1111-4111-8111-111111111111"),
    2,
    "openai",
    "gpt-context",
  );
  function ActiveContextQuery() {
    useQuery({
      queryKey: contextKey,
      queryFn: async () => {
        contextReads += 1;
        return { status: "available" };
      },
    });
    return null;
  }
  const client = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
  const view = render(
    <QueryClientProvider client={client}>
      <ActiveContextQuery />
      <ExternalSourceSettingsPanel apiUrl={apiUrl} />
    </QueryClientProvider>,
  );
  const wikipedia = await view.findByRole("switch", { name: /^Wikipedia/ });
  await waitFor(() => assert.equal(contextReads, 1));

  await userEvent.setup().click(wikipedia);

  await waitFor(() => assert.equal(contextReads, 2));
});
