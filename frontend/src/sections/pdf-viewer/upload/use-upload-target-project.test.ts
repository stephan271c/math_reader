import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";

import type { ProjectRead } from "@/lib/api/backend";
import { useUploadTargetProject } from "./use-upload-target-project";

type EnsureUploadProjectId = (file: File) => Promise<string | null>;

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
}

function UploadTargetProjectProbe({
  ensureProjectByName,
  onEnsureUploadProjectId,
  projectId,
}: {
  ensureProjectByName: (
    name: string,
    options?: { select?: boolean },
  ) => Promise<ProjectRead>;
  onEnsureUploadProjectId: (ensureUploadProjectId: EnsureUploadProjectId) => void;
  projectId: string;
}) {
  const ensureUploadProjectId = useUploadTargetProject({
    ensureProjectByName,
    projectId,
  });

  useEffect(() => {
    onEnsureUploadProjectId(ensureUploadProjectId);
  }, [ensureUploadProjectId, onEnsureUploadProjectId]);

  return null;
}

function renderUploadTargetProjectHarness({
  ensureProjectByName,
  projectId,
}: {
  ensureProjectByName: (
    name: string,
    options?: { select?: boolean },
  ) => Promise<ProjectRead>;
  projectId: string;
}) {
  let ensureUploadProjectId: EnsureUploadProjectId | null = null;
  const view = render(
    createElement(UploadTargetProjectProbe, {
      ensureProjectByName,
      onEnsureUploadProjectId: (nextEnsureUploadProjectId) => {
        ensureUploadProjectId = nextEnsureUploadProjectId;
      },
      projectId,
    }),
  );

  return {
    get ensureUploadProjectId() {
      assert.ok(ensureUploadProjectId);
      return ensureUploadProjectId;
    },
    unmount: view.unmount,
  };
}

test("upload target resolver returns the active project without lookup", async () => {
  const ensureCalls: string[] = [];
  const harness = renderUploadTargetProjectHarness({
    ensureProjectByName: async (name) => {
      ensureCalls.push(name);
      return projectFixture("project-unexpected", name);
    },
    projectId: "project-active",
  });
  const file = new File(["pdf"], "Active.pdf", { type: "application/pdf" });

  try {
    await waitFor(() => {
      assert.ok(harness.ensureUploadProjectId);
    });

    let projectId: string | null = null;
    await act(async () => {
      projectId = await harness.ensureUploadProjectId(file);
    });

    assert.equal(projectId, "project-active");
    assert.deepEqual(ensureCalls, []);
  } finally {
    harness.unmount();
  }
});

test("upload target resolver derives a project name without selecting it", async () => {
  const ensureCalls: Array<{
    name: string;
    options?: { select?: boolean };
  }> = [];
  const ensuredProject = projectFixture("project-derived", "Derived Upload");
  const harness = renderUploadTargetProjectHarness({
    ensureProjectByName: async (name, options) => {
      ensureCalls.push({ name, options });
      return ensuredProject;
    },
    projectId: "",
  });
  const file = new File(["pdf"], "Derived Upload.pdf", {
    type: "application/pdf",
  });

  try {
    await waitFor(() => {
      assert.ok(harness.ensureUploadProjectId);
    });

    let projectId: string | null = null;
    await act(async () => {
      projectId = await harness.ensureUploadProjectId(file);
    });

    assert.equal(projectId, "project-derived");
    assert.deepEqual(ensureCalls, [
      {
        name: "Derived Upload",
        options: { select: false },
      },
    ]);
  } finally {
    harness.unmount();
  }
});

test("upload target resolver propagates project lookup failures", async () => {
  const harness = renderUploadTargetProjectHarness({
    ensureProjectByName: async () => {
      throw new Error("Project lookup failed.");
    },
    projectId: "",
  });
  const file = new File(["pdf"], "Failure.pdf", { type: "application/pdf" });

  try {
    await waitFor(() => {
      assert.ok(harness.ensureUploadProjectId);
    });

    let rejection: unknown;
    await act(async () => {
      try {
        await harness.ensureUploadProjectId(file);
      } catch (error) {
        rejection = error;
      }
    });

    assert.deepEqual(rejection, new Error("Project lookup failed."));
  } finally {
    harness.unmount();
  }
});
