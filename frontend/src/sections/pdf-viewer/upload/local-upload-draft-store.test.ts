import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode, useSyncExternalStore } from "react";
import { renderToString } from "react-dom/server";
import { act, render, waitFor } from "@testing-library/react";
import { hydrateRoot } from "react-dom/client";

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
  return { tempId, projectId, fileName: file.name, file };
}

test("draft commands synchronously remember, update, and forget immutable snapshots", () => {
  const store = new LocalUploadDraftStore();
  const draft = draftFixture(" viewer-temp ", " project-1 ");
  const initialSnapshot = store.getSnapshot();

  store.remember(draft);
  const rememberedSnapshot = store.getSnapshot();
  const remembered = store.getDraft("viewer-temp");
  assert.equal(remembered?.tempId, "viewer-temp");
  assert.equal(remembered?.projectId, "project-1");
  assert.equal(remembered?.file, draft.file);
  assert.equal(Object.isFrozen(rememberedSnapshot), true);
  assert.equal(Object.isFrozen(remembered), true);
  assert.deepEqual(initialSnapshot, {});

  store.update("viewer-temp", {
    backendDocumentId: "backend-1",
    fileName: "Renamed.pdf",
  });
  assert.equal(store.getDraft("viewer-temp")?.backendDocumentId, "backend-1");
  assert.equal(store.getDraft("viewer-temp")?.fileName, "Renamed.pdf");
  assert.equal(remembered?.backendDocumentId, undefined);
  assert.equal(remembered?.fileName, draft.fileName);

  store.forget("viewer-temp");
  assert.equal(store.getDraft("viewer-temp"), undefined);
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
});

test("same-turn commands read each preceding immutable snapshot synchronously", () => {
  const store = new LocalUploadDraftStore();
  const draft = draftFixture("viewer-temp");

  store.remember(draft);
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

  store.remember(draft);
  assert.equal(notifications, 1);
  const rememberedSnapshot = store.getSnapshot();
  store.remember(draft);
  store.update("viewer-temp", {});
  store.update("missing", { fileName: "Missing.pdf" });
  store.retainForProject("project-1");
  store.reconcileOpenPreviews(["viewer-temp"]);
  assert.equal(notifications, 1);
  assert.equal(store.getSnapshot(), rememberedSnapshot);

  store.update("viewer-temp", { fileName: "Changed.pdf" });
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
      store.remember({
        tempId: " ",
        projectId: "project-1",
        fileName: file.name,
        file,
      }),
    /Local upload temp ID is required/,
  );
  assert.throws(
    () =>
      store.remember({
        tempId: "viewer-temp",
        projectId: " ",
        fileName: file.name,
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

test("scope reconciliation preserves auto-created project drafts and clears replacements", () => {
  const store = new LocalUploadDraftStore();
  const createdDraft = draftFixture("created", "project-created");
  const otherDraft = draftFixture("other", "project-other");

  store.reconcileScope("http://api.test", "");
  const openScope = store.createOpenScopeToken("http://api.test");
  assert.ok(openScope);
  assert.equal(store.claimOpenScope(openScope, "project-created"), 0);
  store.remember(createdDraft);
  store.remember(otherDraft);
  store.reconcileScope("http://api.test", "project-created");
  assert.deepEqual(Object.keys(store.getSnapshot()), ["created"]);
  assert.equal(store.getDraft("created")?.file, createdDraft.file);

  store.remember(otherDraft);
  store.reconcileScope("http://api.test", "project-other");
  assert.deepEqual(Object.keys(store.getSnapshot()), ["other"]);

  store.reconcileScope("http://api.test", "");
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);

  store.remember(createdDraft);
  store.reconcileScope("http://api-next.test", "project-created");
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
});

test("scope tokens reject stale API and project transitions", () => {
  const store = new LocalUploadDraftStore();
  store.reconcileScope("http://api.test", "");
  const apiToken = store.createOpenScopeToken("http://api.test");
  assert.ok(apiToken);
  store.reconcileScope("http://api-next.test", "");
  assert.equal(store.claimOpenScope(apiToken, "project-created"), null);

  const projectToken = store.createOpenScopeToken("http://api-next.test");
  assert.ok(projectToken);
  store.reconcileScope("http://api-next.test", "project-other");
  assert.equal(store.claimOpenScope(projectToken, "project-created"), null);
});

test("all empty-scope tokens can claim after the matching project transition", () => {
  const store = new LocalUploadDraftStore();
  store.reconcileScope("http://api.test", "");
  const firstOpenScope = store.createOpenScopeToken("http://api.test");
  const secondOpenScope = store.createOpenScopeToken("http://api.test");
  assert.ok(firstOpenScope);
  assert.ok(secondOpenScope);

  store.reconcileScope("http://api.test", "project-created");

  const firstGeneration = store.claimOpenScope(
    firstOpenScope,
    "project-created",
  );
  const secondGeneration = store.claimOpenScope(
    secondOpenScope,
    "project-created",
  );
  assert.equal(firstGeneration, store.getGeneration());
  assert.equal(secondGeneration, store.getGeneration());
  assert.equal(store.isActiveGeneration(firstGeneration), true);
});

test("a claimed empty-scope handoff remains available to sibling tokens after reconciliation", () => {
  const store = new LocalUploadDraftStore();
  store.reconcileScope("http://api.test", "");
  const firstOpenScope = store.createOpenScopeToken("http://api.test");
  const secondOpenScope = store.createOpenScopeToken("http://api.test");
  assert.ok(firstOpenScope);
  assert.ok(secondOpenScope);

  const firstGeneration = store.claimOpenScope(
    firstOpenScope,
    "project-created",
  );
  assert.equal(firstGeneration, store.getGeneration());

  store.reconcileScope("http://api.test", "project-created");

  const secondGeneration = store.claimOpenScope(
    secondOpenScope,
    "project-created",
  );
  assert.equal(secondGeneration, store.getGeneration());
  assert.equal(store.isActiveGeneration(secondGeneration), true);
});

test("preview reconciliation forgets closed drafts in one snapshot", () => {
  const store = new LocalUploadDraftStore();
  const first = draftFixture("first");
  const second = draftFixture("second");
  let notifications = 0;
  store.remember(first);
  store.remember(second);
  store.subscribe(() => {
    notifications += 1;
  });

  store.reconcileOpenPreviews(["second"]);
  assert.equal(notifications, 1);
  assert.deepEqual(Object.keys(store.getSnapshot()), ["second"]);
  assert.equal(store.getDraft("second")?.file, second.file);
});

test("dispose releases files and invalidates stale generations until reactivated", () => {
  const store = new LocalUploadDraftStore();
  const staleGeneration = store.getGeneration();
  const first = draftFixture("first");
  const stale = draftFixture("stale");
  store.remember(first);

  store.dispose();
  assert.equal(store.getSnapshot(), EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT);
  assert.equal(store.isActiveGeneration(staleGeneration), false);
  store.remember(stale);
  assert.equal(store.getDraft("stale"), undefined);

  store.activate();
  assert.equal(store.isActiveGeneration(staleGeneration), false);
  const activeGeneration = store.getGeneration();
  assert.equal(store.isActiveGeneration(activeGeneration), true);
  store.remember(stale);
  assert.equal(store.getDraft("stale")?.file, stale.file);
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
    store?.remember(draftFixture("strict-mode"));
  });
  await waitFor(() => assert.equal(view.container.textContent, "1"));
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
    store.remember(draftFixture("hydrated"));
  });
  assert.equal(container.textContent, "1");
  await act(async () => root.unmount());
  container.remove();
});
