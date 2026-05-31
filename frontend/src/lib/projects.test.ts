import test from "node:test";
import assert from "node:assert/strict";

import { projectNameFromFileName } from "./projects";

test("projectNameFromFileName uses the filename stem", () => {
  assert.equal(projectNameFromFileName("paper.pdf"), "paper");
  assert.equal(projectNameFromFileName("notes.v2.pdf"), "notes.v2");
});

test("projectNameFromFileName handles paths and empty names", () => {
  assert.equal(
    projectNameFromFileName("/tmp/Geometry Notes.pdf"),
    "Geometry Notes",
  );
  assert.equal(projectNameFromFileName(""), "Untitled Project");
  assert.equal(projectNameFromFileName(".pdf"), "Untitled Project");
});
