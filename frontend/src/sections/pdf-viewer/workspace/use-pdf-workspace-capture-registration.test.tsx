import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { useLayoutEffect } from "react";
import { render } from "@testing-library/react";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
} from "@/lib/pdf/viewer-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import {
  ChatSurfaceProvider,
  useCreateChatSurfaceContext,
  useWorkspaceCaptureReadiness,
  useWorkspaceCaptureRef,
  type WorkspaceCaptureReadiness,
} from "@/sections/chat/run/chat-surface-context";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePdfWorkspaceCaptureRegistration } from "./use-pdf-workspace-capture-registration";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const NOW = "2026-07-15T12:00:00.000Z";
const DEFAULT_SCOPE: VisibleWorkspaceScope = {
  apiUrl: API_URL,
  projectId: PROJECT_ID,
  threadId: null,
};

type CaptureWorkspaceRef = ReturnType<typeof useWorkspaceCaptureRef>;
type RegistrationOptions = Parameters<
  typeof usePdfWorkspaceCaptureRegistration
>[0];

type Registration = Readonly<{
  id: string;
  options: RegistrationOptions;
}>;

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: NOW,
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: [PROJECT_ID],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: NOW,
  };
}

const PROJECT_DOCUMENTS = [
  documentFixture("document-1"),
  documentFixture("document-2"),
];

function viewerSnapshot(
  openDocumentIds: string[],
  activeDocumentId: string | null,
  currentPageByDocument: Record<string, number>,
): PdfViewerRuntimeSnapshot {
  return {
    currentPageByDocument,
    viewerState: {
      activeDocumentId,
      documents: Object.fromEntries(
        openDocumentIds.map((documentId) => [
          documentId,
          documentId.startsWith("local-")
            ? createLocalUploadViewerDocumentSnapshot({
                error: null,
                status: "loaded",
                viewerId: documentId,
              })
            : createProjectViewerDocumentSnapshot({
                error: null,
                id: documentId,
                status: "loaded",
              }),
        ]),
      ),
      openDocumentIds,
    },
  };
}

function createViewerRuntime(initialSnapshot: PdfViewerRuntimeSnapshot) {
  let snapshot = initialSnapshot;
  const getViewerSnapshot = () => snapshot;
  return {
    getViewerSnapshot,
    replaceSnapshot: (nextSnapshot: PdfViewerRuntimeSnapshot) => {
      snapshot = nextSnapshot;
    },
    viewerIdentity: createViewerIdentityTestResolver({
      getViewerState: () => snapshot.viewerState,
    }),
  };
}

function registrationOptions({
  hydratedScope,
  projectDocuments = PROJECT_DOCUMENTS,
  projectDocumentsReadyForWorkspaceSync = true,
  runtime,
  scope = DEFAULT_SCOPE,
}: {
  hydratedScope?: VisibleWorkspaceScope | null;
  projectDocuments?: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  runtime: ReturnType<typeof createViewerRuntime>;
  scope?: VisibleWorkspaceScope;
}): RegistrationOptions {
  return {
    getViewerSnapshot: runtime.getViewerSnapshot,
    hydratedScope: hydratedScope === undefined ? { ...scope } : hydratedScope,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope,
    viewerIdentity: runtime.viewerIdentity,
  };
}

function CaptureRegistration({ options }: { options: RegistrationOptions }) {
  usePdfWorkspaceCaptureRegistration(options);
  return null;
}

function CaptureRefProbe({
  onCaptureRef,
}: {
  onCaptureRef: (captureRef: CaptureWorkspaceRef) => void;
}) {
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  useLayoutEffect(() => {
    onCaptureRef(captureWorkspaceRef);
  }, [captureWorkspaceRef, onCaptureRef]);
  return null;
}

function CaptureReadinessProbe({
  onReadiness,
}: {
  onReadiness: (readiness: WorkspaceCaptureReadiness) => void;
}) {
  const readiness = useWorkspaceCaptureReadiness();
  useLayoutEffect(() => {
    onReadiness(readiness);
  }, [onReadiness, readiness]);
  return null;
}

function CaptureHarness({
  onCaptureRef,
  onReadiness,
  registrations,
}: {
  onCaptureRef: (captureRef: CaptureWorkspaceRef) => void;
  onReadiness: (readiness: WorkspaceCaptureReadiness) => void;
  registrations: Registration[];
}) {
  const chatSurface = useCreateChatSurfaceContext();
  return (
    <ChatSurfaceProvider value={chatSurface}>
      {registrations.map((registration) => (
        <CaptureRegistration
          key={registration.id}
          options={registration.options}
        />
      ))}
      <CaptureRefProbe onCaptureRef={onCaptureRef} />
      <CaptureReadinessProbe onReadiness={onReadiness} />
    </ChatSurfaceProvider>
  );
}

function renderRegistrations(initialRegistrations: Registration[]) {
  let captureWorkspaceRef: CaptureWorkspaceRef | null = null;
  let readiness: WorkspaceCaptureReadiness = "pending";
  const onCaptureRef = (captureRef: CaptureWorkspaceRef) => {
    captureWorkspaceRef = captureRef;
  };
  const view = render(
    <CaptureHarness
      onCaptureRef={onCaptureRef}
      onReadiness={(nextReadiness) => {
        readiness = nextReadiness;
      }}
      registrations={initialRegistrations}
    />,
  );
  const getCaptureRef = () => {
    assert.ok(captureWorkspaceRef);
    return captureWorkspaceRef;
  };
  const rerender = (registrations: Registration[]) => {
    view.rerender(
      <CaptureHarness
        onCaptureRef={onCaptureRef}
        onReadiness={(nextReadiness) => {
          readiness = nextReadiness;
        }}
        registrations={registrations}
      />,
    );
  };
  return { getCaptureRef, getReadiness: () => readiness, rerender, view };
}

test("capture waits for a semantically equal hydrated scope", () => {
  const runtime = createViewerRuntime(
    viewerSnapshot(["document-1"], "document-1", { "document-1": 3 }),
  );
  const visibleScope = { ...DEFAULT_SCOPE, threadId: "thread-b" };
  const pending = registrationOptions({
    hydratedScope: null,
    runtime,
    scope: visibleScope,
  });
  const { getCaptureRef, getReadiness, rerender, view } = renderRegistrations([
    { id: "runtime", options: pending },
  ]);

  assert.equal(getCaptureRef().current, null);
  assert.equal(getReadiness(), "pending");

  const reconstructedScope = { ...pending.scope };
  assert.notEqual(reconstructedScope, pending.scope);

  rerender([
    {
      id: "runtime",
      options: { ...pending, hydratedScope: reconstructedScope },
    },
  ]);
  assert.ok(getCaptureRef().current);
  assert.equal(getReadiness(), "ready");

  rerender([
    {
      id: "runtime",
      options: {
        ...pending,
        hydratedScope: { ...pending.scope },
        projectDocumentsReadyForWorkspaceSync: false,
      },
    },
  ]);
  assert.equal(getCaptureRef().current, null);
  assert.equal(getReadiness(), "pending");

  rerender([
    {
      id: "runtime",
      options: { ...pending, readiness: "failed" },
    },
  ]);
  assert.equal(getCaptureRef().current, null);
  assert.equal(getReadiness(), "failed");
  view.unmount();
});

for (const threadId of [null, "thread-1"] as const) {
  test(`hydrated ${threadId ? "selected-thread" : "new-chat"} scope registers its exact capture`, () => {
    const runtime = createViewerRuntime(
      viewerSnapshot(["document-1", "document-2"], "document-2", {
        "document-1": 3,
        "document-2": 7,
      }),
    );
    const { getCaptureRef, view } = renderRegistrations([
      {
        id: "runtime",
        options: registrationOptions({
          runtime,
          scope: { ...DEFAULT_SCOPE, threadId },
        }),
      },
    ]);

    assert.deepEqual(getCaptureRef().current?.(), {
      scope: { apiUrl: API_URL, projectId: PROJECT_ID, threadId },
      payload: {
        activeDocumentId: "document-2",
        openDocumentIds: ["document-1", "document-2"],
        pageByDocumentId: { "document-1": 3, "document-2": 7 },
      },
    });
    view.unmount();
  });
}

test("capture reads the live viewer snapshot when invoked without re-registering", () => {
  const runtime = createViewerRuntime(
    viewerSnapshot(["document-1"], "document-1", { "document-1": 2 }),
  );
  const { getCaptureRef, view } = renderRegistrations([
    { id: "runtime", options: registrationOptions({ runtime }) },
  ]);
  const captureWorkspace = getCaptureRef().current;
  assert.ok(captureWorkspace);

  runtime.replaceSnapshot(
    viewerSnapshot(["document-2"], "document-2", { "document-2": 9 }),
  );

  assert.equal(getCaptureRef().current, captureWorkspace);
  assert.deepEqual(captureWorkspace(), {
    scope: { apiUrl: API_URL, projectId: PROJECT_ID, threadId: null },
    payload: {
      activeDocumentId: "document-2",
      openDocumentIds: ["document-2"],
      pageByDocumentId: { "document-2": 9 },
    },
  });
  view.unmount();
});

test("an empty hydrated viewer produces an explicit empty workspace", () => {
  const runtime = createViewerRuntime(viewerSnapshot([], null, {}));
  const { getCaptureRef, view } = renderRegistrations([
    { id: "runtime", options: registrationOptions({ runtime }) },
  ]);

  assert.deepEqual(getCaptureRef().current?.(), {
    scope: { apiUrl: API_URL, projectId: PROJECT_ID, threadId: null },
    payload: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  });
  view.unmount();
});

test("capture omits local-only and cross-project viewer documents", () => {
  const runtime = createViewerRuntime(
    viewerSnapshot(
      ["document-1", "local-preview", "document-other-project"],
      "document-other-project",
      {
        "document-1": 4,
        "document-other-project": 8,
        "local-preview": 6,
      },
    ),
  );
  const { getCaptureRef, view } = renderRegistrations([
    { id: "runtime", options: registrationOptions({ runtime }) },
  ]);

  assert.deepEqual(getCaptureRef().current?.(), {
    scope: { apiUrl: API_URL, projectId: PROJECT_ID, threadId: null },
    payload: {
      activeDocumentId: "document-1",
      openDocumentIds: ["document-1"],
      pageByDocumentId: { "document-1": 4 },
    },
  });
  view.unmount();
});

for (const replacement of [
  {
    label: "API",
    scope: {
      ...DEFAULT_SCOPE,
      apiUrl: "http://replacement-api.test",
      threadId: "thread-1",
    },
  },
  {
    label: "project",
    scope: { ...DEFAULT_SCOPE, projectId: "project-2", threadId: "thread-1" },
  },
  {
    label: "thread",
    scope: { ...DEFAULT_SCOPE, threadId: "thread-2" },
  },
] as const) {
  test(`${replacement.label} replacement makes the previous capture unavailable`, () => {
    const runtime = createViewerRuntime(
      viewerSnapshot(["document-1"], "document-1", { "document-1": 5 }),
    );
    const initialOptions = registrationOptions({
      runtime,
      scope: { ...DEFAULT_SCOPE, threadId: "thread-1" },
    });
    const { getCaptureRef, rerender, view } = renderRegistrations([
      { id: "runtime", options: initialOptions },
    ]);
    const replacementOptions = registrationOptions({
      hydratedScope: initialOptions.scope,
      runtime,
      scope: replacement.scope,
    });

    assert.ok(getCaptureRef().current);
    rerender([{ id: "runtime", options: replacementOptions }]);
    assert.equal(getCaptureRef().current, null);

    rerender([
      {
        id: "runtime",
        options: {
          ...replacementOptions,
          hydratedScope: { ...replacementOptions.scope },
        },
      },
    ]);
    assert.ok(getCaptureRef().current);
    view.unmount();
  });
}

test("obsolete cleanup cannot clear a newer registration", () => {
  const oldRuntime = createViewerRuntime(
    viewerSnapshot(["document-1"], "document-1", { "document-1": 3 }),
  );
  const replacementRuntime = createViewerRuntime(
    viewerSnapshot(["document-2"], "document-2", { "document-2": 7 }),
  );
  const oldRegistration = {
    id: "old",
    options: registrationOptions({
      runtime: oldRuntime,
      scope: { ...DEFAULT_SCOPE, threadId: "thread-1" },
    }),
  };
  const replacementRegistration = {
    id: "replacement",
    options: registrationOptions({
      runtime: replacementRuntime,
      scope: { ...DEFAULT_SCOPE, threadId: "thread-2" },
    }),
  };
  const { getCaptureRef, rerender, view } = renderRegistrations([
    oldRegistration,
  ]);

  rerender([oldRegistration, replacementRegistration]);
  const replacementCapture = getCaptureRef().current;
  assert.ok(replacementCapture);
  const replacementWorkspace = replacementCapture();
  assert.ok(replacementWorkspace);
  assert.equal(replacementWorkspace.scope.threadId, "thread-2");

  rerender([replacementRegistration]);
  assert.equal(getCaptureRef().current, replacementCapture);
  const currentWorkspace = getCaptureRef().current?.();
  assert.ok(currentWorkspace);
  assert.equal(currentWorkspace.scope.threadId, "thread-2");
  view.unmount();
});
