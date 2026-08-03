import assert from "node:assert/strict";
import test from "node:test";

import { ocrPreferencesEqual } from "./ocr-settings";

test("ocrPreferencesEqual gives explicit results for absent preferences", () => {
  assert.equal(ocrPreferencesEqual(null, null), true);
  assert.equal(ocrPreferencesEqual(undefined, null), true);
  assert.equal(ocrPreferencesEqual({ provider: "glmocr" }, null), false);
  assert.equal(ocrPreferencesEqual(undefined, { provider: "glmocr" }), false);
});

test("ocrPreferencesEqual compares every provider preference field", () => {
  assert.equal(
    ocrPreferencesEqual({ provider: "glmocr" }, { provider: "glmocr" }),
    true,
  );
  assert.equal(
    ocrPreferencesEqual(
      { provider: "mineru", mineru_executable: null },
      { provider: "mineru", mineru_executable: null },
    ),
    true,
  );
  assert.equal(
    ocrPreferencesEqual(
      { provider: "mineru", mineru_executable: "/opt/mineru" },
      { provider: "mineru", mineru_executable: "/usr/bin/mineru" },
    ),
    false,
  );
  assert.equal(
    ocrPreferencesEqual(
      { provider: "mineru", mineru_executable: null },
      { provider: "glmocr" },
    ),
    false,
  );
});
