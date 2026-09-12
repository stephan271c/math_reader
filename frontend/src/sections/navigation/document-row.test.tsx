import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, render, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { createProjectViewerDocumentSnapshot } from "@/lib/pdf/viewer-state";
import { ProjectDocumentList } from "./project-document-list";

async function settle() {
  await act(async () => {
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => resolve()),
    );
  });
}

function list(
  document: ProjectDocumentSummaryRead,
  events: string[],
  viewerError?: string,
) {
  return (
    <ProjectDocumentList
      projectDocuments={[document]}
      pendingArxivImports={[]}
      removingDocumentId={null}
      retryingDocumentIds={new Set()}
      viewerIdentity={{
        backendDocumentIdForViewerId: (id) => id,
        openViewerDocumentIdForBackendId: () => null,
      }}
      viewerState={{
        activeDocumentId: null,
        openDocumentIds: [],
        documents: viewerError
          ? {
              [document.id]: createProjectViewerDocumentSnapshot({
                id: document.id,
                name: document.title,
                status: "error",
                error: viewerError,
              }),
            }
          : {},
      }}
      activateDocument={() => events.push("activate")}
      closeDocument={async () => {
        events.push("close");
      }}
      openDocument={async () => {
        events.push("open");
      }}
      requestRemoveDocument={() => events.push("remove")}
      retryUpload={() => events.push("upload")}
      onRetryProcessing={async (intent) => {
        events.push(intent.type);
      }}
    />
  );
}

test("processing details and retry stay independent of opening a PDF, and remain open through status updates", async () => {
  const events: string[] = [];
  const document: ProjectDocumentSummaryRead = {
    id: "paper",
    title: "Paper",
    processing_status: {
      phase: "ocr",
      failure: "failed",
      completed: 2,
      total: 10,
    },
  };
  const user = userEvent.setup();
  const view = render(list(document, events));
  assert.equal(view.queryByRole("button", { name: "Retry OCR" }), null);
  await user.click(
    view.getByRole("button", { name: "Processing details for Paper: Issue" }),
  );
  await settle();
  const dialog = view.getByRole("dialog", { name: "Paper" });
  assert.ok(within(dialog).getByText("OCR failed after 2/10 pages"));
  assert.deepEqual(events, []);
  await user.click(within(dialog).getByRole("button", { name: "Retry OCR" }));
  assert.deepEqual(events, ["retry-ocr"]);
  view.rerender(
    list(
      {
        ...document,
        processing_status: {
          phase: "ocr",
          failure: null,
          completed: 0,
          total: null,
        },
      },
      events,
    ),
  );
  await settle();
  assert.ok(within(view.getByRole("dialog")).getByText("OCR pending"));
  assert.equal(view.queryByRole("button", { name: "Retry OCR" }), null);
  view.rerender(
    list(
      {
        ...document,
        processing_status: {
          phase: "ready",
          failure: null,
          completed: 0,
          total: null,
        },
      },
      events,
    ),
  );
  await settle();
  assert.ok(within(view.getByRole("dialog")).getByText("Ready"));
  await user.click(
    view.getByRole("button", { name: "Close processing details" }),
  );
  await settle();
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(
    window.document.activeElement,
    view.getByRole("button", { name: "Document actions for Paper" }),
  );
  await user.click(view.getByRole("button", { name: "Open Paper" }));
  assert.deepEqual(events, ["retry-ocr", "open"]);
});

test("a healthy document exposes details from its menu with keyboard focus restored on Escape", async () => {
  const events: string[] = [];
  const document: ProjectDocumentSummaryRead = {
    id: "paper",
    title: "Paper",
    processing_status: {
      phase: "ready",
      failure: null,
      completed: 0,
      total: null,
    },
  };
  const user = userEvent.setup();
  const view = render(list(document, events));
  assert.equal(
    view.queryByRole("button", { name: /Processing details for/ }),
    null,
  );
  const trigger = view.getByRole("button", {
    name: "Document actions for Paper",
  });
  await user.click(trigger);
  await settle();
  await user.click(view.getByRole("menuitem", { name: "Processing details" }));
  await settle();
  assert.equal(view.queryByRole("menu"), null);
  const dialog = view.getByRole("dialog", { name: "Paper" });
  assert.ok(dialog.contains(window.document.activeElement));
  assert.deepEqual(events, []);
  await user.keyboard("[Escape]");
  await settle();
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(window.document.activeElement, trigger);

  await user.click(trigger);
  await settle();
  await user.click(view.getByRole("menuitem", { name: "Processing details" }));
  await settle();
  const openButton = view.getByRole("button", { name: "Open Paper" });
  await user.click(openButton);
  await settle();
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(window.document.activeElement, openButton);
  assert.deepEqual(events, ["open"]);
});

test("a reader error preserves backend diagnostics and the correct recovery action", async () => {
  const events: string[] = [];
  const document: ProjectDocumentSummaryRead = {
    id: "paper",
    title: "Paper",
    metadata_status: "failed",
    processing_status: {
      phase: "embedding",
      failure: "interrupted",
      completed: 3,
      total: 8,
    },
  };
  const user = userEvent.setup();
  const view = render(list(document, events, "PDF data is unavailable."));
  await user.click(
    view.getByRole("button", {
      name: "Processing details for Paper: Can't open",
    }),
  );
  await settle();
  const dialog = view.getByRole("dialog");
  assert.ok(
    within(dialog).getByText(
      /Embedding interrupted after 3\/8 chunks.*Title and concept extraction failed/,
    ),
  );
  assert.ok(within(dialog).getByText("PDF data is unavailable."));
  await user.click(
    within(dialog).getByRole("button", { name: "Resume indexing" }),
  );
  assert.deepEqual(events, ["resume-indexing"]);
  await user.keyboard("[Escape]");
  await settle();
});
