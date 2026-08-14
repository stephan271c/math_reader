import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ExternalSourceSettingResponse } from "@/lib/api-client/types.gen";
import { ExternalSourceSettingsPanel } from "./external-source-settings-panel";

const apiUrl = "http://external-source-settings.test";

function settings(): ExternalSourceSettingResponse[] {
  const createdAt = "2026-08-14T12:00:00Z";
  return [
    {
      source: "nlab",
      enabled: true,
      preference_version: 1,
      created_at: createdAt,
      updated_at: createdAt,
    },
    {
      source: "stacks",
      enabled: true,
      preference_version: 1,
      created_at: createdAt,
      updated_at: createdAt,
    },
    {
      source: "arxiv",
      enabled: true,
      preference_version: 1,
      created_at: createdAt,
      updated_at: createdAt,
    },
    {
      source: "wikipedia",
      enabled: false,
      preference_version: 1,
      created_at: createdAt,
      updated_at: createdAt,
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
      preference_version: 2,
      updated_at: "2026-08-14T12:01:00Z",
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
      preference_version: 2,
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
