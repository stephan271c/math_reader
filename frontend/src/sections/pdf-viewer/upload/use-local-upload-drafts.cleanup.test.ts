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
}: {
  initialDrafts: LocalUploadDraft[];
  openViewerDocumentIds: string[];
}) {
  let draftsByTempId: Record<string, LocalUploadDraft> = {};
  let seeded = false;

  function Harness({
    nextOpenViewerDocumentIds,
  }: {
    nextOpenViewerDocumentIds: string[];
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
      apiUrl: "http://api.test",
      clearAllLocalUploadDrafts: drafts.clearAllLocalUploadDrafts,
      forgetLocalUploadDraft: drafts.forgetLocalUploadDraft,
      localUploadDraftsByTempId: drafts.localUploadDraftsByTempId,
      openViewerDocumentIds: nextOpenViewerDocumentIds,
      projectId: "project-1",
    });
    return null;
  }

  const view = render(
    createElement(Harness, {
      nextOpenViewerDocumentIds: openViewerDocumentIds,
    }),
  );
  return {
    getDrafts: () => draftsByTempId,
    rerender: (nextOpenViewerDocumentIds: string[]) => {
      view.rerender(createElement(Harness, { nextOpenViewerDocumentIds }));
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

  harness.rerender([]);

  await waitFor(() => {
    assert.deepEqual(harness.getDrafts(), {});
  });
});
