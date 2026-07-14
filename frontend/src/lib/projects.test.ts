import test from "node:test";
import assert from "node:assert/strict";

import type { ProjectRead } from "@/lib/api/backend";
import {
  normalizeActiveProjectId,
  projectNameFromFileName,
  resolveActiveProjectId,
} from "./projects";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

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

test("normalizeActiveProjectId returns requested project when valid", () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];

  assert.equal(normalizeActiveProjectId(projects, "project-2"), "project-2");
  assert.equal(normalizeActiveProjectId(projects, "missing"), "project-1");
  assert.equal(normalizeActiveProjectId(projects, ""), "project-1");
  assert.equal(normalizeActiveProjectId([], "project-1"), "");
});

test("resolveActiveProjectId prefers valid URL project over persisted state", () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];

  assert.equal(
    resolveActiveProjectId({
      hasProjectIdQuery: true,
      persistedProjectId: "project-1",
      projects,
      requestedProjectId: "project-2",
    }),
    "project-2",
  );
});

test("resolveActiveProjectId uses persisted project only when URL lacks project query", () => {
  const projects = [projectFixture("project-1"), projectFixture("project-2")];

  assert.equal(
    resolveActiveProjectId({
      hasProjectIdQuery: false,
      persistedProjectId: "project-2",
      projects,
      requestedProjectId: "",
    }),
    "project-2",
  );
  assert.equal(
    resolveActiveProjectId({
      hasProjectIdQuery: true,
      persistedProjectId: "project-2",
      projects,
      requestedProjectId: "missing",
    }),
    "project-1",
  );
});
