import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  LocalUploadOpenOperationOwner,
  type LocalUploadOpenOperationPorts,
} from "./local-upload-open-operation-owner";

function deferred<T>() {
  let reject!: (reason?: unknown) => void;
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function fileFixture(name: string): File {
  return new File([name], name, { type: "application/pdf" });
}

function createPorts(options: {
  preview: ReturnType<typeof deferred<void>>;
  project: ReturnType<typeof deferred<string | null>>;
  suffix: string;
}) {
  const events: string[] = [];
  const ports: LocalUploadOpenOperationPorts = {
    createTempId: () => `temp-${options.suffix}`,
    getUploadProjectId: async () => options.project.promise,
    hasPreview: () => true,
    openPreview: async () => options.preview.promise,
    remember: ({ tempId }) => events.push(`remember:${tempId}`),
    reportPreviewError: () => events.push("preview-error"),
    reportProjectResolutionError: () => events.push("project-error"),
    startUpload: ({ tempId }) => events.push(`upload:${tempId}`),
  };
  return { events, ports };
}

async function flushContinuation(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

test("current open remembers and uploads after both awaited boundaries", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  owner.reconcileScope("http://api.test", "project-1");
  const project = deferred<string | null>();
  const preview = deferred<void>();
  const { events, ports } = createPorts({ preview, project, suffix: "one" });

  const opened = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("One.pdf"),
      projectId: "project-1",
    },
    ports,
  );
  project.resolve("project-1");
  await flushContinuation();
  preview.resolve();
  await opened;

  assert.deepEqual(events, ["remember:temp-one", "upload:temp-one"]);
});

test("API replacement during project resolution makes success and failure inert", async () => {
  for (const outcome of ["resolve", "reject"] as const) {
    const owner = new LocalUploadOpenOperationOwner();
    owner.reconcileScope("http://api-old.test", "");
    const project = deferred<string | null>();
    const preview = deferred<void>();
    const { events, ports } = createPorts({
      preview,
      project,
      suffix: outcome,
    });
    const opened = owner.open(
      {
        apiUrl: "http://api-old.test",
        file: fileFixture(`${outcome}.pdf`),
        projectId: "",
      },
      ports,
    );

    owner.reconcileScope("http://api-new.test", "");
    if (outcome === "resolve") project.resolve("project-created");
    else project.reject(new Error("stale project failure"));
    await opened;
    assert.deepEqual(events, []);
  }
});

test("project replacement during preview opening makes success and failure inert", async () => {
  for (const outcome of ["resolve", "reject"] as const) {
    const owner = new LocalUploadOpenOperationOwner();
    owner.reconcileScope("http://api.test", "project-1");
    const project = deferred<string | null>();
    const preview = deferred<void>();
    const { events, ports } = createPorts({
      preview,
      project,
      suffix: outcome,
    });
    const opened = owner.open(
      {
        apiUrl: "http://api.test",
        file: fileFixture(`${outcome}.pdf`),
        projectId: "project-1",
      },
      ports,
    );
    project.resolve("project-1");
    await flushContinuation();

    owner.reconcileScope("http://api.test", "project-2");
    if (outcome === "resolve") preview.resolve();
    else preview.reject(new Error("stale preview failure"));
    await opened;
    assert.deepEqual(events, []);
  }
});

test("matching empty-scope siblings survive an actual resolved-project handoff", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  owner.reconcileScope("http://api.test", "");
  const firstProject = deferred<string | null>();
  const secondProject = deferred<string | null>();
  const firstPreview = deferred<void>();
  const secondPreview = deferred<void>();
  const first = createPorts({
    preview: firstPreview,
    project: firstProject,
    suffix: "first",
  });
  const second = createPorts({
    preview: secondPreview,
    project: secondProject,
    suffix: "second",
  });

  const firstOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("First.pdf"),
      projectId: "",
    },
    first.ports,
  );
  const secondOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Second.pdf"),
      projectId: "",
    },
    second.ports,
  );
  firstProject.resolve("project-created");
  await flushContinuation();
  owner.reconcileScope("http://api.test", "project-created");
  secondProject.resolve("project-created");
  await flushContinuation();
  firstPreview.resolve();
  secondPreview.resolve();
  await Promise.all([firstOpen, secondOpen]);

  assert.deepEqual(first.events, ["remember:temp-first", "upload:temp-first"]);
  assert.deepEqual(second.events, [
    "remember:temp-second",
    "upload:temp-second",
  ]);
});

test("route-first handoff waits for each matching resolver result", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  owner.reconcileScope("http://api.test", "");
  const firstProject = deferred<string | null>();
  const secondProject = deferred<string | null>();
  const firstPreview = deferred<void>();
  const secondPreview = deferred<void>();
  const first = createPorts({
    preview: firstPreview,
    project: firstProject,
    suffix: "first-route",
  });
  const second = createPorts({
    preview: secondPreview,
    project: secondProject,
    suffix: "second-route",
  });
  const firstOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("First Route.pdf"),
      projectId: "",
    },
    first.ports,
  );
  const secondOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Second Route.pdf"),
      projectId: "",
    },
    second.ports,
  );

  owner.reconcileScope("http://api.test", "project-created");
  await flushContinuation();
  assert.deepEqual(first.events, []);
  assert.deepEqual(second.events, []);

  firstProject.resolve("project-created");
  await flushContinuation();
  firstPreview.resolve();
  await firstOpen;
  assert.deepEqual(first.events, [
    "remember:temp-first-route",
    "upload:temp-first-route",
  ]);
  assert.deepEqual(second.events, []);

  secondProject.resolve("project-created");
  await flushContinuation();
  secondPreview.resolve();
  await secondOpen;
  assert.deepEqual(second.events, [
    "remember:temp-second-route",
    "upload:temp-second-route",
  ]);
});

test("route-only and unrelated empty-project handoffs are rejected", async () => {
  const routeOnlyOwner = new LocalUploadOpenOperationOwner();
  routeOnlyOwner.reconcileScope("http://api.test", "");
  const routeProject = deferred<string | null>();
  const routePreview = deferred<void>();
  const route = createPorts({
    preview: routePreview,
    project: routeProject,
    suffix: "route",
  });
  const routeOpen = routeOnlyOwner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Route.pdf"),
      projectId: "",
    },
    route.ports,
  );
  routeOnlyOwner.reconcileScope("http://api.test", "project-created");
  await flushContinuation();
  assert.deepEqual(route.events, []);
  routeOnlyOwner.dispose();
  routeProject.resolve("project-created");
  await routeOpen;
  assert.deepEqual(route.events, []);

  const owner = new LocalUploadOpenOperationOwner();
  owner.reconcileScope("http://api.test", "");
  const firstProject = deferred<string | null>();
  const siblingProject = deferred<string | null>();
  const first = createPorts({
    preview: deferred<void>(),
    project: firstProject,
    suffix: "first",
  });
  const sibling = createPorts({
    preview: deferred<void>(),
    project: siblingProject,
    suffix: "sibling",
  });
  void owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("First.pdf"),
      projectId: "",
    },
    first.ports,
  );
  const siblingOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Sibling.pdf"),
      projectId: "",
    },
    sibling.ports,
  );
  owner.reconcileScope("http://api.test", "project-created");
  firstProject.resolve("project-created");
  await flushContinuation();
  siblingProject.resolve("project-unrelated");
  await siblingOpen;
  assert.deepEqual(sibling.events, []);
});

test("current project-resolution failure is reported", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  owner.reconcileScope("http://api.test", "");
  const project = deferred<string | null>();
  const { events, ports } = createPorts({
    preview: deferred<void>(),
    project,
    suffix: "failure",
  });
  const opened = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Failure.pdf"),
      projectId: "",
    },
    ports,
  );
  project.reject(new Error("project failed"));
  await opened;
  assert.deepEqual(events, ["project-error"]);
});

test("dispose at either await boundary stays inert after activation", async () => {
  const projectOwner = new LocalUploadOpenOperationOwner();
  projectOwner.reconcileScope("http://api.test", "");
  const project = deferred<string | null>();
  const projectPorts = createPorts({
    preview: deferred<void>(),
    project,
    suffix: "project",
  });
  const projectOpen = projectOwner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Project.pdf"),
      projectId: "",
    },
    projectPorts.ports,
  );
  projectOwner.dispose();
  projectOwner.activate();
  projectOwner.reconcileScope("http://api.test", "project-created");
  project.resolve("project-created");
  await projectOpen;
  assert.deepEqual(projectPorts.events, []);

  const replayProject = deferred<string | null>();
  const replayPreview = deferred<void>();
  const replayPorts = createPorts({
    preview: replayPreview,
    project: replayProject,
    suffix: "replay",
  });
  const replayOpen = projectOwner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Replay.pdf"),
      projectId: "project-created",
    },
    replayPorts.ports,
  );
  replayProject.resolve("project-created");
  await flushContinuation();
  replayPreview.resolve();
  await replayOpen;
  assert.deepEqual(replayPorts.events, [
    "remember:temp-replay",
    "upload:temp-replay",
  ]);

  const previewOwner = new LocalUploadOpenOperationOwner();
  previewOwner.reconcileScope("http://api.test", "project-1");
  const previewProject = deferred<string | null>();
  const preview = deferred<void>();
  const previewPorts = createPorts({
    preview,
    project: previewProject,
    suffix: "preview",
  });
  const previewOpen = previewOwner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Preview.pdf"),
      projectId: "project-1",
    },
    previewPorts.ports,
  );
  previewProject.resolve("project-1");
  await flushContinuation();
  previewOwner.dispose();
  previewOwner.activate();
  previewOwner.reconcileScope("http://api.test", "project-1");
  preview.reject(new Error("stale preview"));
  await previewOpen;
  assert.deepEqual(previewPorts.events, []);
});
