import test from "node:test";
import assert from "node:assert/strict";

import { chooseLargestElementByArea } from "./embedpdf-layout-elements";

test("chooses the candidate with the largest positive finite area", () => {
  const candidates = [
    { id: "small", area: 25 },
    { id: "largest", area: 120 },
    { id: "medium", area: 80 },
  ];

  assert.equal(
    chooseLargestElementByArea(candidates, (candidate) => candidate.area)?.id,
    "largest",
  );
});

test("ignores candidates with unusable areas", () => {
  const candidates = [
    { id: "zero", area: 0 },
    { id: "negative", area: -1 },
    { id: "nan", area: Number.NaN },
    { id: "valid", area: 12 },
  ];

  assert.equal(
    chooseLargestElementByArea(candidates, (candidate) => candidate.area)?.id,
    "valid",
  );
});

test("returns null when no candidate has a positive finite area", () => {
  assert.equal(
    chooseLargestElementByArea(
      [{ area: 0 }, { area: Number.POSITIVE_INFINITY }],
      (candidate) => candidate.area,
    ),
    null,
  );
});
