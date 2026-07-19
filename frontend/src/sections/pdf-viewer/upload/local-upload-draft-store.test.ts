import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode, useSyncExternalStore } from "react";
import { renderToString } from "react-dom/server";
import { act, render, waitFor } from "@testing-library/react";
import { hydrateRoot } from "react-dom/client";

import { createLocalUploadViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { useViewerDocumentIdentityController } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT,
  LocalUploadDraftStore,
} from "./local-upload-draft-store";
import type { LocalUploadDraft } from "./local-upload-types";
import { useLocalUploadDrafts } from "./use-local-upload-drafts";

function draftFixture(
  tempId: string,
  projectId = "project-1",
): LocalUploadDraft {
  const file = new File([tempId], `${tempId}.pdf`, {
    type: "application/pdf",
  });
  return { projectId, file };
}

test("draft commands synchronously remember, update, and forget immutable snapshots", () => {
  const store = new LocalUploadDraftStore();
  const draft = draftFixture(" viewer-temp ", " project-1 ");
  const initialSnapshot = store.getSnapshot();

  store.remember(" viewer-temp ", draft);
  const rememberedSnapshot = store.getSnapshot();
  const remembered = store.getDraft("viewer-temp");
  assert.equal(remembered?.projectId, "project-1");
  assert.equal(remembered?.file, draft.file);
  assert.equal("tempId" in (remembered ?? {}), false);
  assert.equal("fileName" in (remembered ?? {}), false);
  assert.equal(Object.isFrozen(rememberedSnapshot), true);
  assert.equal(Object.isFrozen(remembered), true);
  assert.deepEqual(initialSnapshot, {});

  store.update("viewer-temp", {
    backendDocumentId: "backend-1",
  });
  assert.equal(store.getDraft("viewer-temp")?.backendDocumentId, "backend-1");
  assert.equal(store.getDraft("viewer-temp")?.file.name, draft.file.name);
  assert.equal(remembered?.backendDocumentId, undefined);
  assert.equal(remembered?.file, draft.file);

  store.forget("viewer-temp");
  assert.equal(store.getDraft("viewer-temp"), undefined);
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
});

test("same-turn commands read each preceding immutable snapshot synchronously", () => {
  const store = new LocalUploadDraftStore();
  const draft = draftFixture("viewer-temp");

  store.remember("viewer-temp", draft);
  assert.equal(store.getDraft("viewer-temp")?.file, draft.file);
  store.update("viewer-temp", { projectId: " project-2 " });
  assert.equal(store.getDraft("viewer-temp")?.projectId, "project-2");
  store.retainForProject("project-2");
  assert.equal(store.getDraft("viewer-temp")?.file, draft.file);
  store.forget("viewer-temp");
  assert.deepEqual(store.getSnapshot(), {});
});

test("effective commands notify once and equivalent commands do not notify", () => {
  const store = new LocalUploadDraftStore();
  const draft = draftFixture("viewer-temp");
  let notifications = 0;
  store.subscribe(() => {
    notifications += 1;
  });

  store.remember("viewer-temp", draft);
  assert.equal(notifications, 1);
  const rememberedSnapshot = store.getSnapshot();
  store.remember("viewer-temp", draft);
  store.update("viewer-temp", {});
  store.update("missing", { uploadRequestId: "missing-request" });
  store.retainForProject("project-1");
  store.reconcileOpenPreviews(["viewer-temp"]);
  assert.equal(notifications, 1);
  assert.equal(store.getSnapshot(), rememberedSnapshot);

  store.update("viewer-temp", { uploadRequestId: "request-1" });
  assert.equal(notifications, 2);
  store.clear();
  assert.equal(notifications, 3);
  store.clear();
  assert.equal(notifications, 3);
});

test("commands preserve temp and project id validation", () => {
  const store = new LocalUploadDraftStore();
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  assert.throws(
    () =>
      store.remember(" ", {
        projectId: "project-1",
        file,
      }),
    /Local upload temp ID is required/,
  );
  assert.throws(
    () =>
      store.remember("viewer-temp", {
        projectId: " ",
        file,
      }),
    /Local upload project ID is required/,
  );
  assert.throws(() => store.forget(""), /Local upload temp ID is required/);
  assert.throws(
    () => store.retainForProject(""),
    /Local upload project ID is required/,
  );
});

test("scope reconciliation retains the visible project and clears replacements", () => {
  const store = new LocalUploadDraftStore();
  const createdDraft = draftFixture("created", "project-created");
  const otherDraft = draftFixture("other", "project-other");

  store.reconcileScope("http://api.test", "");
  store.remember("created", createdDraft);
  store.remember("other", otherDraft);
  store.reconcileScope("http://api.test", "project-created");
  assert.deepEqual(Object.keys(store.getSnapshot()), ["created"]);
  assert.equal(store.getDraft("created")?.file, createdDraft.file);

  store.remember("other", otherDraft);
  store.reconcileScope("http://api.test", "project-other");
  assert.deepEqual(Object.keys(store.getSnapshot()), ["other"]);

  store.reconcileScope("http://api.test", "");
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);

  store.remember("created", createdDraft);
  store.reconcileScope("http://api-next.test", "project-created");
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
});

test("preview reconciliation forgets closed drafts in one snapshot", () => {
  const store = new LocalUploadDraftStore();
  const first = draftFixture("first");
  const second = draftFixture("second");
  let notifications = 0;
  store.remember("first", first);
  store.remember("second", second);
  store.subscribe(() => {
    notifications += 1;
  });

  store.reconcileOpenPreviews(["second"]);
  assert.equal(notifications, 1);
  assert.deepEqual(Object.keys(store.getSnapshot()), ["second"]);
  assert.equal(store.getDraft("second")?.file, second.file);
});

test("dispose releases files and keeps commands inert until reactivated", () => {
  const store = new LocalUploadDraftStore();
  const first = draftFixture("first");
  const stale = draftFixture("stale");
  store.remember("first", first);

  store.dispose();
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
  store.remember("stale", stale);
  assert.equal(store.getDraft("stale"), undefined);

  store.activate();
  store.remember("stale", stale);
  assert.equal(store.getDraft("stale")?.file, stale.file);
});

test("draft store API has no open-attempt tokens or generations", () => {
  const store = new LocalUploadDraftStore();
  assert.equal("getGeneration" in store, false);
  assert.equal("isActiveGeneration" in store, false);
  assert.equal("createOpenScopeToken" in store, false);
  assert.equal("claimOpenScope" in store, false);
});

test("the draft hook remains subscribed after Strict Mode lifecycle replay", async () => {
  let store: LocalUploadDraftStore | null = null;

  function DraftCount() {
    const drafts = useLocalUploadDrafts();
    store = drafts.localUploadDraftStore;
    return createElement(
      "span",
      null,
      Object.keys(drafts.localUploadDraftsByTempId).length,
    );
  }

  const view = render(
    createElement(StrictMode, null, createElement(DraftCount)),
  );
  assert.equal(view.container.textContent, "0");
  assert.ok(store);
  act(() => {
    store?.remember("strict-mode", draftFixture("strict-mode"));
  });
  await waitFor(() => assert.equal(view.container.textContent, "1"));
  view.unmount();
});

test("draft-derived backend IDs preserve identity unless a mapping changes", () => {
  const viewerState = {
    activeDocumentId: "viewer-temp",
    documents: {
      "viewer-temp": createLocalUploadViewerDocumentSnapshot({
        error: null,
        name: "viewer-temp.pdf",
        status: "loaded",
        viewerId: "viewer-temp",
      }),
    },
    openDocumentIds: ["viewer-temp"],
  };
  const getViewerState = () => viewerState;
  let store: LocalUploadDraftStore | null = null;
  let backendIds: Record<string, string> | null = null;
  let viewerIdentity: ReturnType<
    typeof useViewerDocumentIdentityController
  > | null = null;
  const getViewerIdentity = () => {
    if (!viewerIdentity) throw new Error("Expected viewer identity");
    return viewerIdentity;
  };

  function Harness() {
    const drafts = useLocalUploadDrafts();
    store = drafts.localUploadDraftStore;
    backendIds = drafts.localUploadBackendDocumentIds;
    viewerIdentity = useViewerDocumentIdentityController({
      getViewerState,
      localUploadBackendDocumentIds: backendIds,
    });
    return null;
  }

  const view = render(createElement(Harness));
  assert.ok(store);
  assert.ok(backendIds);
  const emptyBackendIds = backendIds;
  const emptyViewerIdentity = getViewerIdentity();
  const draft = draftFixture("viewer-temp");

  act(() => {
    store?.remember("viewer-temp", draft);
  });
  assert.equal(backendIds, emptyBackendIds);
  assert.equal(viewerIdentity, emptyViewerIdentity);

  act(() => {
    store?.update("viewer-temp", {
      uploadRequestId: "request-1",
    });
  });
  assert.equal(backendIds, emptyBackendIds);
  assert.equal(viewerIdentity, emptyViewerIdentity);

  act(() => {
    store?.update("viewer-temp", { backendDocumentId: "backend-1" });
  });
  assert.deepEqual(backendIds, { "viewer-temp": "backend-1" });
  assert.notEqual(backendIds, emptyBackendIds);
  assert.notEqual(viewerIdentity, emptyViewerIdentity);
  const firstMappedBackendIds = backendIds;
  const firstMappedViewerIdentity = getViewerIdentity();
  assert.equal(
    getViewerIdentity().backendDocumentIdForViewerId("viewer-temp"),
    "backend-1",
  );

  act(() => {
    store?.update("viewer-temp", { backendDocumentId: "backend-2" });
  });
  assert.deepEqual(backendIds, { "viewer-temp": "backend-2" });
  assert.notEqual(backendIds, firstMappedBackendIds);
  assert.notEqual(viewerIdentity, firstMappedViewerIdentity);
  assert.equal(
    getViewerIdentity().backendDocumentIdForViewerId("viewer-temp"),
    "backend-2",
  );
  const secondMappedBackendIds = backendIds;
  const secondMappedViewerIdentity = getViewerIdentity();

  act(() => {
    store?.forget("viewer-temp");
  });
  assert.deepEqual(backendIds, {});
  assert.notEqual(backendIds, secondMappedBackendIds);
  assert.notEqual(viewerIdentity, secondMappedViewerIdentity);
  assert.equal(
    getViewerIdentity().backendDocumentIdForViewerId("viewer-temp"),
    null,
  );
  view.unmount();
});

test("server subscribers and first hydration read share the stable empty snapshot", async () => {
  const store = new LocalUploadDraftStore();
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
  assert.equal(store.getServerSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
  assert.equal(store.getServerSnapshot(), store.getServerSnapshot());

  function DraftCount() {
    const snapshot = useSyncExternalStore(
      store.subscribe,
      store.getSnapshot,
      store.getServerSnapshot,
    );
    return createElement("span", null, Object.keys(snapshot).length);
  }

  const markup = renderToString(createElement(DraftCount));
  assert.equal(markup, "<span>0</span>");
  const container = document.createElement("div");
  container.innerHTML = markup;
  document.body.append(container);
  const root = hydrateRoot(container, createElement(DraftCount));
  await act(async () => undefined);
  assert.equal(container.textContent, "0");

  await act(async () => {
    store.remember("hydrated", draftFixture("hydrated"));
  });
  assert.equal(container.textContent, "1");
  await act(async () => root.unmount());
  container.remove();
});
