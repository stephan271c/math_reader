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
  initialDrafts,
  openViewerDocumentIds,
  projectId = "project-1",
}: {
  initialDrafts: Record<string, LocalUploadDraft>;
  openViewerDocumentIds: string[];
  projectId?: string;
}) {
  let draftsByTempId: Record<string, LocalUploadDraft> = {};
  let currentOpenViewerDocumentIds = openViewerDocumentIds;
  let currentProjectId = projectId;
  let seeded = false;

  function Harness({
    nextOpenViewerDocumentIds,
    nextProjectId,
  }: {
    nextOpenViewerDocumentIds: string[];
    nextProjectId: string;
  }) {
    const drafts = useLocalUploadDrafts();
    draftsByTempId = drafts.localUploadDraftsByTempId;

    useEffect(() => {
      if (seeded) return;
      seeded = true;
      for (const [tempId, draft] of Object.entries(initialDrafts)) {
        drafts.localUploadDraftStore.remember(tempId, draft);
      }
    }, [drafts.localUploadDraftStore]);

    useLocalUploadDraftCleanup({
      localUploadDraftStore: drafts.localUploadDraftStore,
      localUploadDraftsByTempId: drafts.localUploadDraftsByTempId,
      openViewerDocumentIds: nextOpenViewerDocumentIds,
      projectId: nextProjectId,
    });
    return null;
  }

  const view = render(
    createElement(Harness, {
      nextOpenViewerDocumentIds: openViewerDocumentIds,
      nextProjectId: projectId,
    }),
  );
  return {
    getDrafts: () => draftsByTempId,
    rerender: (
      next: {
        openViewerDocumentIds?: string[];
        projectId?: string;
      } = {},
    ) => {
      currentOpenViewerDocumentIds =
        next.openViewerDocumentIds ?? currentOpenViewerDocumentIds;
      currentProjectId = next.projectId ?? currentProjectId;
      view.rerender(
        createElement(Harness, {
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
    initialDrafts: {
      "viewer-temp": {
        projectId: "project-1",
        file,
        backendDocumentId: "backend-doc",
      },
    },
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

test("an initial empty project clears already committed drafts", async () => {
  const file = new File(["pdf"], "Created.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    projectId: "",
    initialDrafts: {
      "viewer-created": {
        projectId: "project-created",
        file,
      },
    },
    openViewerDocumentIds: ["viewer-created"],
  });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });

  harness.rerender({ projectId: "project-created" });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});

test("project scope retains only drafts for the visible project", async () => {
  const createdFile = new File(["created"], "Created.pdf", {
    type: "application/pdf",
  });
  const otherFile = new File(["other"], "Other.pdf", {
    type: "application/pdf",
  });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: {
      "viewer-created": {
        projectId: "project-created",
        file: createdFile,
      },
      "viewer-other": {
        projectId: "project-other",
        file: otherFile,
      },
    },
    openViewerDocumentIds: ["viewer-created", "viewer-other"],
    projectId: "project-created",
  });

  await waitFor(() => {
    assert.equal(harness.getDrafts()["viewer-created"]?.file, createdFile);
    assert.equal(harness.getDrafts()["viewer-other"], undefined);
  });

  harness.rerender({ projectId: "project-other" });

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});

test("project changes to empty clear all local upload drafts", async () => {
  const file = new File(["pdf"], "Local.pdf", { type: "application/pdf" });
  const harness = renderLocalUploadDraftCleanupHarness({
    initialDrafts: {
      "viewer-temp": {
        projectId: "project-1",
        file,
      },
    },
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
