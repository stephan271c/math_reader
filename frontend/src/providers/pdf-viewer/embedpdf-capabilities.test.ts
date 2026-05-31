import assert from "node:assert/strict";
import { test } from "node:test";

import { taskToPromise } from "./embedpdf-capabilities";

test("taskToPromise unwraps EmbedPDF toPromise tasks", async () => {
  await assert.doesNotReject(async () => {
    const value = await taskToPromise({
      toPromise: async () => "done",
    });
    assert.equal(value, "done");
  });
});

test("taskToPromise unwraps EmbedPDF wait tasks", async () => {
  const value = await taskToPromise({
    wait: (resolve) => resolve(42),
  });

  assert.equal(value, 42);
});

test("taskToPromise accepts plain values and promises", async () => {
  assert.equal(await taskToPromise("plain"), "plain");
  assert.equal(await taskToPromise(Promise.resolve("promise")), "promise");
});
