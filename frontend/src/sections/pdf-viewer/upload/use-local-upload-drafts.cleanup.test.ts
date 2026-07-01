import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect } from "react";
import { render, waitFor } from "@testing-library/react";

import type { LocalUploadDraft } from "./local-upload-types";
import {
  useLocalUploadDraftCleanup,
  useLocalUploadDrafts,
} from "./use-local-upload-drafts";

function renderLocalUploadDraftCleanupHarness({
  apiUrl = "http://api.test",
  initialDrafts,
  openViewerDocumentIds,
  projectId = "project-1",
}: {
  apiUrl?: string;
  initialDrafts: LocalUploadDraft[];
  openViewerDocumentIds: string[];
  projectId?: string;
}) {
  let draftsByTempId: Record<string, LocalUploadDraft> = {};
  let currentApiUrl = apiUrl;
  let currentOpenViewerDocumentIds = openViewerDocumentIds;
  let currentProjectId = projectId;
  let seeded = false;

  function Harness({
    nextApiUrl,
    nextOpenViewerDocumentIds,
    nextProjectId,
  }: {
    nextApiUrl: string;
    nextOpenViewerDocumentIds: string[];
    nextProjectId: string;
  }) {
    const drafts = useLocalUploadDrafts();
    draftsByTempId = drafts.localUploadDraftsByTempId;

    useEffect(() => {
      if (seeded) return;
      seeded = true;
      for (const draft of initialDrafts) {
        drafts.rememberLocalUploadDraft(draft);
      }
    }, [drafts.rememberLocalUploadDraft]);

    useLocalUploadDraftCleanup({
      apiUrl: nextApiUrl,
      clearAllLocalUploadDrafts: drafts.clearAllLocalUploadDrafts,
      forgetLocalUploadDraft: drafts.forgetLocalUploadDraft,
      localUploadDraftsByTempId: drafts.localUploadDraftsByTempId,
      openViewerDocumentIds: nextOpenViewerDocumentIds,
      projectId: nextProjectId,
      retainLocalUploadDraftsForProject:
        drafts.retainLocalUploadDraftsForProject,
    });
    return null;
  }

  const view = render(
    createElement(Harness, {
      nextApiUrl: apiUrl,
      nextOpenViewerDocumentIds: openViewerDocumentIds,
      nextProjectId: projectId,
    }),
  );
  return {
    getDrafts: () => draftsByTempId,
    rerender: (
      next: {
        apiUrl?: string;
        openViewerDocumentIds?: string[];
        projectId?: string;
      } = {},
    ) => {
      currentApiUrl = next.apiUrl ?? currentApiUrl;
      currentOpenViewerDocumentIds =
        next.openViewerDocumentIds ?? currentOpenViewerDocumentIds;
      currentProjectId = next.projectId ?? currentProjectId;
      view.rerender(
        createElement(Harness, {
          nextApiUrl: currentApiUrl,
          nextOpenViewerDocumentIds: currentOpenViewerDocumentIds,
          nextProjectId: currentProjectId,
        }),
      );
    },
  };
}

test("closed local upload previews forget their browser file drafts", async () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: [
      {
        tempId: "viewer-temp",
        projectId: "project-1",
        fileName: "Local.pdf",
        file,
        backendDocumentId: "backend-doc",
      },
    ],
    openViewerDocumentIds: ["viewer-temp"],
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-temp"]?.file, file);
  });

  harness.rerender({ openViewerDocumentIds: [] });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});

test("project selection to a draft project retains that local upload draft", async () => {
  const file = new File(["pdf"], "Created.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    projectId: "",
    initialDrafts: [
      {
        tempId: "viewer-created",
        projectId: "project-created",
        fileName: "Created.pdf",
        file,
      },
    ],
    openViewerDocumentIds: ["viewer-created"],
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-created"]?.file, file);
  });

  harness.rerender({ projectId: "project-created" });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-created"]?.file, file);
  });
});

test("project selection to a different project removes stale local upload drafts", async () => {
  const createdFile = new File(["created"], "Created.pdf", {
    type: "application/pdf",
  });
  const otherFile = new File(["other"], "Other.pdf", {
    type: "application/pdf",
  });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: [
      {
        tempId: "viewer-created",
        projectId: "project-created",
        fileName: "Created.pdf",
        file: createdFile,
      },
      {
        tempId: "viewer-other",
        projectId: "project-other",
        fileName: "Other.pdf",
        file: otherFile,
      },
    ],
    openViewerDocumentIds: ["viewer-created", "viewer-other"],
    projectId: "project-created",
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-created"]?.file, createdFile);
    assert.equal(harness.getDrafts()["viewer-other"]?.file, otherFile);
  });

  harness.rerender({ projectId: "project-other" });

  await waitFor(() => {
    assert.deepEqual(Object.keys(harness.getDrafts()), ["viewer-other"]);
    assert.equal(harness.getDrafts()["viewer-other"]?.file, otherFile);
  });
});

test("api url changes clear all local upload drafts", async () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: [
      {
        tempId: "viewer-temp",
        projectId: "project-1",
        fileName: "Local.pdf",
        file,
      },
    ],
    openViewerDocumentIds: ["viewer-temp"],
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-temp"]?.file, file);
  });

  harness.rerender({ apiUrl: "http://api-next.test" });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});

test("project changes to empty clear all local upload drafts", async () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: [
      {
        tempId: "viewer-temp",
        projectId: "project-1",
        fileName: "Local.pdf",
        file,
      },
    ],
    openViewerDocumentIds: ["viewer-temp"],
    projectId: "project-1",
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-temp"]?.file, file);
  });

  harness.rerender({ projectId: "" });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});
