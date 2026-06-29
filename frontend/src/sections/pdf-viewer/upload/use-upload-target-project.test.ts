import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useEffect } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import type { ProjectRead } from "@/lib/backend-api";
import { useUploadTargetProject } from "./use-upload-target-project";

type GetUploadProjectId = (file: File) => Promise<string | null>;

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
}

function UploadTargetProjectProbe({
  apiUrl,
  ensureProjectByName,
  onGetUploadProjectId,
  projectId,
}: {
  apiUrl: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead | null>;
  onGetUploadProjectId: (getUploadProjectId: GetUploadProjectId) => void;
  projectId: string;
}) {
  const getUploadProjectId = useUploadTargetProject({
    apiUrl,
    ensureProjectByName,
    projectId,
  });

  useEffect(() => {
    onGetUploadProjectId(getUploadProjectId);
  }, [getUploadProjectId, onGetUploadProjectId]);

  return null;
}

function renderUploadTargetProjectHarness({
  apiUrl = "http://api.test",
  ensureProjectByName,
  projectId,
}: {
  apiUrl?: string;
  ensureProjectByName: (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ) => Promise<ProjectRead | null>;
  projectId: string;
}) {
  let getUploadProjectId: GetUploadProjectId | null = null;
  const view = render(
    createElement(UploadTargetProjectProbe, {
      apiUrl,
      ensureProjectByName,
      onGetUploadProjectId: (nextGetUploadProjectId) => {
        getUploadProjectId = nextGetUploadProjectId;
      },
      projectId,
    }),
  );

  return {
    get getUploadProjectId() {
      assert.ok(getUploadProjectId);
      return getUploadProjectId;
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
      assert.ok(harness.getUploadProjectId);
    });

    let projectId: string | null = null;
    await act(async () => {
      projectId = await harness.getUploadProjectId(file);
    });

    assert.equal(projectId, "project-active");
    assert.deepEqual(ensureCalls, []);
  } finally {
    harness.unmount();
  }
});

test("upload target resolver derives a project name and selects ensured project", async () => {
  const ensureCalls: Array<{
    name: string;
    options?: { apiUrl?: string; select?: boolean };
  }> = [];
  const ensuredProject = projectFixture("project-derived", "Derived Upload");
  const harness = renderUploadTargetProjectHarness({
    apiUrl: "http://api.upload.test",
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
      assert.ok(harness.getUploadProjectId);
    });

    let projectId: string | null = null;
    await act(async () => {
      projectId = await harness.getUploadProjectId(file);
    });

    assert.equal(projectId, "project-derived");
    assert.deepEqual(ensureCalls, [
      {
        name: "Derived Upload",
        options: { apiUrl: "http://api.upload.test", select: true },
      },
    ]);
  } finally {
    harness.unmount();
  }
});

test("upload target resolver abandons stale api selection without a failure toast", async () => {
  const toastCount = toast.getToasts().length;
  const ensureCalls: Array<{
    name: string;
    options?: { apiUrl?: string; select?: boolean };
  }> = [];
  const harness = renderUploadTargetProjectHarness({
    apiUrl: "http://api.upload.test",
    ensureProjectByName: async (name, options) => {
      ensureCalls.push({ name, options });
      return null;
    },
    projectId: "",
  });
  const file = new File(["pdf"], "Stale Api.pdf", {
    type: "application/pdf",
  });

  try {
    await waitFor(() => {
      assert.ok(harness.getUploadProjectId);
    });

    let projectId: string | null = "project-not-null";
    await act(async () => {
      projectId = await harness.getUploadProjectId(file);
    });

    assert.equal(projectId, null);
    assert.deepEqual(ensureCalls, [
      {
        name: "Stale Api",
        options: { apiUrl: "http://api.upload.test", select: true },
      },
    ]);
    assert.equal(toast.getToasts().length, toastCount);
  } finally {
    harness.unmount();
  }
});

test("upload target resolver owns upload failure toast", async (t) => {
  const originalConsoleError = console.error;
  const toastCount = toast.getToasts().length;
  console.error = () => {};
  t.after(() => {
    console.error = originalConsoleError;
  });
  const harness = renderUploadTargetProjectHarness({
    ensureProjectByName: async () => {
      throw new Error("Project lookup failed.");
    },
    projectId: "",
  });
  const file = new File(["pdf"], "Failure.pdf", { type: "application/pdf" });

  try {
    await waitFor(() => {
      assert.ok(harness.getUploadProjectId);
    });

    let projectId: string | null = "project-not-null";
    await act(async () => {
      projectId = await harness.getUploadProjectId(file);
    });

    assert.equal(projectId, null);
    assert.equal(toast.getToasts().length, toastCount + 1);
    assert.equal(lastToast().title, "Upload failed");
    assert.equal(lastToast().description, "Project lookup failed.");
  } finally {
    harness.unmount();
  }
});
