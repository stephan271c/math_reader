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

interface CurrentScope {
  current: { apiUrl: string; projectId: string };
}

function createPorts(options: {
  currentScope: CurrentScope;
  preview: ReturnType<typeof deferred<void>>;
  project: ReturnType<typeof deferred<string | null>>;
  selection: ReturnType<typeof deferred<void>>;
  suffix: string;
}) {
  const events: string[] = [];
  const openedPreviews: Array<{
    file: File;
    fileName: string;
    tempId: string;
  }> = [];
  const rememberedDrafts: Array<{
    draft: { file: File; projectId: string };
    tempId: string;
  }> = [];
  const ports: LocalUploadOpenOperationPorts = {
    createTempId: () => `temp-${options.suffix}`,
    getUploadProjectId: async () => options.project.promise,
    hasPreview: () => true,
    openPreview: async (input) => {
      openedPreviews.push(input);
      const { tempId } = input;
      events.push(`preview:${tempId}`);
      await options.preview.promise;
    },
    readCurrentScope: () => options.currentScope.current,
    remember: (tempId, draft) => {
      rememberedDrafts.push({ draft, tempId });
      events.push(`remember:${tempId}`);
    },
    reportPreviewError: () => events.push("preview-error"),
    reportProjectResolutionError: () => events.push("project-error"),
    selectProject: async (projectId) => {
      events.push(`select:${projectId}`);
      await options.selection.promise;
    },
    startUpload: ({ tempId }) => events.push(`upload:${tempId}`),
  };
  return {
    events,
    openedPreviews,
    ports,
    preview: options.preview,
    project: options.project,
    rememberedDrafts,
    selection: options.selection,
  };
}

async function flushContinuation(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

test("current-project open skips selection and completes independently", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "project-1" },
  };
  const first = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
    suffix: "first",
  });
  const second = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
    suffix: "second",
  });

  const firstFile = fileFixture("First.pdf");
  const secondFile = fileFixture("Second.pdf");
  const firstOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: firstFile,
      projectId: "project-1",
    },
    first.ports,
  );
  const secondOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: secondFile,
      projectId: "project-1",
    },
    second.ports,
  );
  first.project.resolve("project-1");
  second.project.resolve("project-1");
  await flushContinuation();
  first.preview.resolve();
  second.preview.resolve();
  await Promise.all([firstOpen, secondOpen]);

  assert.deepEqual(first.events, [
    "preview:temp-first",
    "remember:temp-first",
    "upload:temp-first",
  ]);
  assert.deepEqual(second.events, [
    "preview:temp-second",
    "remember:temp-second",
    "upload:temp-second",
  ]);
  assert.deepEqual(first.openedPreviews, [
    { file: firstFile, fileName: firstFile.name, tempId: "temp-first" },
  ]);
  assert.deepEqual(first.rememberedDrafts, [
    {
      draft: { file: firstFile, projectId: "project-1" },
      tempId: "temp-first",
    },
  ]);
  const rememberedDraft = first.rememberedDrafts[0];
  assert.ok(rememberedDraft);
  assert.equal("fileName" in rememberedDraft.draft, false);
  assert.equal("tempId" in rememberedDraft.draft, false);
});

test("empty-project open records its target before explicit selection", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "" },
  };
  const project = deferred<string | null>();
  const selection = deferred<void>();
  const preview = deferred<void>();
  const harness = createPorts({
    currentScope,
    preview,
    project,
    selection,
    suffix: "created",
  });
  const opened = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Created.pdf"),
      projectId: "",
    },
    harness.ports,
  );

  project.resolve("project-created");
  await flushContinuation();
  assert.deepEqual(harness.events, ["select:project-created"]);

  currentScope.current = {
    apiUrl: "http://api.test",
    projectId: "project-created",
  };
  await flushContinuation();
  assert.deepEqual(harness.events, ["select:project-created"]);

  selection.resolve();
  await flushContinuation();
  assert.deepEqual(harness.events, [
    "select:project-created",
    "preview:temp-created",
  ]);

  preview.resolve();
  await opened;
  assert.deepEqual(harness.events, [
    "select:project-created",
    "preview:temp-created",
    "remember:temp-created",
    "upload:temp-created",
  ]);
});

test("route publication alone never authorizes an unresolved attempt", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "" },
  };
  const project = deferred<string | null>();
  const harness = createPorts({
    currentScope,
    preview: deferred<void>(),
    project,
    selection: deferred<void>(),
    suffix: "unresolved",
  });
  const opened = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Unresolved.pdf"),
      projectId: "",
    },
    harness.ports,
  );

  currentScope.current = {
    apiUrl: "http://api.test",
    projectId: "project-created",
  };
  project.resolve("project-created");
  await opened;

  assert.deepEqual(harness.events, []);
});

test("API or project replacement makes provisioning success and failure inert", async () => {
  for (const replacement of [
    { apiUrl: "http://api-next.test", projectId: "" },
    { apiUrl: "http://api.test", projectId: "project-unrelated" },
  ]) {
    for (const outcome of ["resolve", "reject"] as const) {
      const owner = new LocalUploadOpenOperationOwner();
      const currentScope: CurrentScope = {
        current: { apiUrl: "http://api.test", projectId: "" },
      };
      const project = deferred<string | null>();
      const harness = createPorts({
        currentScope,
        preview: deferred<void>(),
        project,
        selection: deferred<void>(),
        suffix: `${replacement.apiUrl}-${outcome}`,
      });
      const opened = owner.open(
        {
          apiUrl: "http://api.test",
          file: fileFixture(`${outcome}.pdf`),
          projectId: "",
        },
        harness.ports,
      );

      currentScope.current = replacement;
      if (outcome === "resolve") project.resolve("project-created");
      else project.reject(new Error("stale project failure"));
      await opened;

      assert.deepEqual(harness.events, []);
    }
  }
});

test("current provisioning failure is reported", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "" },
  };
  const project = deferred<string | null>();
  const harness = createPorts({
    currentScope,
    preview: deferred<void>(),
    project,
    selection: deferred<void>(),
    suffix: "failure",
  });
  const opened = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Failure.pdf"),
      projectId: "",
    },
    harness.ports,
  );

  project.reject(new Error("project failed"));
  await opened;
  assert.deepEqual(harness.events, ["project-error"]);
});

test("missing and mismatched project IDs stop before selection or preview", async () => {
  for (const scenario of [
    { capturedProjectId: "", resolvedProjectId: "   " },
    { capturedProjectId: "project-1", resolvedProjectId: "project-2" },
  ]) {
    const owner = new LocalUploadOpenOperationOwner();
    const currentScope: CurrentScope = {
      current: {
        apiUrl: "http://api.test",
        projectId: scenario.capturedProjectId,
      },
    };
    const project = deferred<string | null>();
    const harness = createPorts({
      currentScope,
      preview: deferred<void>(),
      project,
      selection: deferred<void>(),
      suffix: "invalid",
    });
    const opened = owner.open(
      {
        apiUrl: "http://api.test",
        file: fileFixture("Invalid.pdf"),
        projectId: scenario.capturedProjectId,
      },
      harness.ports,
    );

    project.resolve(scenario.resolvedProjectId);
    await opened;
    assert.deepEqual(harness.events, []);
  }
});

test("unrelated replacement during selection makes success and failure inert", async () => {
  for (const outcome of ["resolve", "reject"] as const) {
    const owner = new LocalUploadOpenOperationOwner();
    const currentScope: CurrentScope = {
      current: { apiUrl: "http://api.test", projectId: "" },
    };
    const project = deferred<string | null>();
    const selection = deferred<void>();
    const harness = createPorts({
      currentScope,
      preview: deferred<void>(),
      project,
      selection,
      suffix: `selection-${outcome}`,
    });
    const opened = owner.open(
      {
        apiUrl: "http://api.test",
        file: fileFixture(`Selection ${outcome}.pdf`),
        projectId: "",
      },
      harness.ports,
    );
    project.resolve("project-created");
    await flushContinuation();

    currentScope.current = {
      apiUrl: "http://api.test",
      projectId: "project-unrelated",
    };
    if (outcome === "resolve") selection.resolve();
    else selection.reject(new Error("stale selection failure"));
    await opened;

    assert.deepEqual(harness.events, ["select:project-created"]);
  }
});

test("overlapping empty opens independently continue to the same resolved target", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "" },
  };
  const first = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
    suffix: "first",
  });
  const second = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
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

  first.project.resolve("project-created");
  second.project.resolve("project-created");
  await flushContinuation();
  assert.deepEqual(first.events, ["select:project-created"]);
  assert.deepEqual(second.events, ["select:project-created"]);

  currentScope.current = {
    apiUrl: "http://api.test",
    projectId: "project-created",
  };
  first.selection.resolve();
  second.selection.resolve();
  await flushContinuation();
  first.preview.resolve();
  second.preview.resolve();
  await Promise.all([firstOpen, secondOpen]);

  assert.deepEqual(first.events, [
    "select:project-created",
    "preview:temp-first",
    "remember:temp-first",
    "upload:temp-first",
  ]);
  assert.deepEqual(second.events, [
    "select:project-created",
    "preview:temp-second",
    "remember:temp-second",
    "upload:temp-second",
  ]);
});

test("overlapping different targets only continue against the latest exact route", async () => {
  const owner = new LocalUploadOpenOperationOwner();
  const currentScope: CurrentScope = {
    current: { apiUrl: "http://api.test", projectId: "" },
  };
  const first = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
    suffix: "first-target",
  });
  const second = createPorts({
    currentScope,
    preview: deferred<void>(),
    project: deferred<string | null>(),
    selection: deferred<void>(),
    suffix: "second-target",
  });
  const firstOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("First Target.pdf"),
      projectId: "",
    },
    first.ports,
  );
  const secondOpen = owner.open(
    {
      apiUrl: "http://api.test",
      file: fileFixture("Second Target.pdf"),
      projectId: "",
    },
    second.ports,
  );

  first.project.resolve("project-first");
  second.project.resolve("project-second");
  await flushContinuation();
  currentScope.current = {
    apiUrl: "http://api.test",
    projectId: "project-second",
  };
  first.selection.resolve();
  second.selection.resolve();
  await flushContinuation();
  second.preview.resolve();
  await Promise.all([firstOpen, secondOpen]);

  assert.deepEqual(first.events, ["select:project-first"]);
  assert.deepEqual(second.events, [
    "select:project-second",
    "preview:temp-second-target",
    "remember:temp-second-target",
    "upload:temp-second-target",
  ]);
});

test("project replacement during preview makes success and failure inert", async () => {
  for (const outcome of ["resolve", "reject"] as const) {
    const owner = new LocalUploadOpenOperationOwner();
    const currentScope: CurrentScope = {
      current: { apiUrl: "http://api.test", projectId: "project-1" },
    };
    const project = deferred<string | null>();
    const preview = deferred<void>();
    const harness = createPorts({
      currentScope,
      preview,
      project,
      selection: deferred<void>(),
      suffix: `preview-${outcome}`,
    });
    const opened = owner.open(
      {
        apiUrl: "http://api.test",
        file: fileFixture(`Preview ${outcome}.pdf`),
        projectId: "project-1",
      },
      harness.ports,
    );
    project.resolve("project-1");
    await flushContinuation();

    currentScope.current = {
      apiUrl: "http://api.test",
      projectId: "project-2",
    };
    if (outcome === "resolve") preview.resolve();
    else preview.reject(new Error("stale preview failure"));
    await opened;

    assert.deepEqual(harness.events, [`preview:temp-preview-${outcome}`]);
  }
});

test("dispose at every awaited boundary leaves old attempts inert after activation", async () => {
  for (const boundary of ["project", "selection", "preview"] as const) {
    const owner = new LocalUploadOpenOperationOwner();
    const currentScope: CurrentScope = {
      current: {
        apiUrl: "http://api.test",
        projectId: boundary === "preview" ? "project-1" : "",
      },
    };
    const project = deferred<string | null>();
    const selection = deferred<void>();
    const preview = deferred<void>();
    const harness = createPorts({
      currentScope,
      preview,
      project,
      selection,
      suffix: boundary,
    });
    const opened = owner.open(
      {
        apiUrl: "http://api.test",
        file: fileFixture(`${boundary}.pdf`),
        projectId: currentScope.current.projectId,
      },
      harness.ports,
    );

    if (boundary !== "project") {
      project.resolve(
        boundary === "selection" ? "project-created" : "project-1",
      );
      await flushContinuation();
    }
    owner.dispose();
    owner.activate();
    if (boundary === "project") project.resolve("project-created");
    if (boundary === "selection") {
      currentScope.current = {
        apiUrl: "http://api.test",
        projectId: "project-created",
      };
      selection.resolve();
    }
    if (boundary === "preview") preview.resolve();
    await opened;

    assert.deepEqual(
      harness.events,
      boundary === "selection"
        ? ["select:project-created"]
        : boundary === "preview"
          ? ["preview:temp-preview"]
          : [],
    );
  }
});
