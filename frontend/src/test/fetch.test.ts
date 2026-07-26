import assert from "node:assert/strict";
import test from "node:test";

import { guardedFetch } from "@/test/fetch-guard";
import {
  jsonResponse,
  structuredErrorResponse,
  withExpectedFetch,
} from "@/test/fetch";

test("unmatched fetch is denied by default", async () => {
  assert.equal(globalThis.fetch, guardedFetch);
  await assert.rejects(
    fetch("https://api.test/unexpected"),
    /Unexpected fetch in test: GET https:\/\/api\.test\/unexpected/,
  );
});

test("scoped expectations cover success and restore the default guard", async () => {
  const result = await withExpectedFetch(
    [
      {
        method: "POST",
        respond: (_request, recorded) =>
          jsonResponse({ admitted: recorded.jsonBody }),
        url: "https://api.test/items",
      },
    ],
    async () => {
      const response = await fetch("https://api.test/items", {
        body: JSON.stringify({ name: "item" }),
        headers: { "content-type": "application/json" },
        method: "POST",
      });
      return response.json();
    },
  );

  assert.deepEqual(result, { admitted: { name: "item" } });
  assert.equal(globalThis.fetch, guardedFetch);
});

test("scoped expectations return structured API errors", async () => {
  await withExpectedFetch(
    [
      {
        respond: structuredErrorResponse(
          "item_conflict",
          "Item already exists.",
          409,
          { field: "name" },
        ),
        url: "https://api.test/items/one",
      },
    ],
    async () => {
      const response = await fetch("https://api.test/items/one");
      assert.equal(response.status, 409);
      assert.deepEqual(await response.json(), {
        error: {
          code: "item_conflict",
          details: { field: "name" },
          message: "Item already exists.",
          request_id: "req_test",
        },
      });
    },
  );
});

test("an aborted expected request rejects without consuming the expectation", async () => {
  const controller = new AbortController();
  controller.abort(new DOMException("cancelled", "AbortError"));

  await assert.rejects(
    withExpectedFetch(
      [
        {
          respond: jsonResponse({ unreachable: true }),
          url: "https://api.test/slow",
        },
      ],
      () => fetch("https://api.test/slow", { signal: controller.signal }),
    ),
    (error: Error) => error.name === "AbortError",
  );
  assert.equal(globalThis.fetch, guardedFetch);
});

test("unexpected requests fail with the observed and expected contracts", async () => {
  await assert.rejects(
    withExpectedFetch(
      [
        {
          method: "PUT",
          respond: jsonResponse({ ok: true }),
          url: "https://api.test/expected",
        },
      ],
      () => fetch("https://api.test/other"),
    ),
    /Unexpected fetch in test: GET https:\/\/api\.test\/other; expected PUT/,
  );
  assert.equal(globalThis.fetch, guardedFetch);
});
