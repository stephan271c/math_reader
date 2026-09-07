import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  boundedWait,
  projectA,
  projectB,
  renderRuntimeHarness,
  threadA,
  waitForRemoteThread,
  waitForStopped,
} from "./chat-runtime-test-support";

async function openPendingSelectionReview(
  harness: ReturnType<typeof renderRuntimeHarness>,
) {
  const input = within(harness.container).getByPlaceholderText(
    "Ask about the open PDFs...",
  );
  const composer = input.closest("form");
  assert.ok(composer);
  fireEvent.click(
    within(composer).getByRole("button", { name: /^\d+ selections?$/ }),
  );
  return within(
    await within(document.body).findByRole("dialog", {
      name: /^\d+ selections? review$/,
    }),
  );
}

test(
  "successful delayed initialization captures current workspace and selections at final admission",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Selection removed before admission",
      renderChatPanel: true,
      workspaceStateForRegistration: (registrationNumber) => ({
        activeDocumentId: `registration-${registrationNumber}`,
        openDocumentIds: [`registration-${registrationNumber}`],
        pageByDocumentId: { [`registration-${registrationNumber}`]: 7 },
      }),
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(input, "Delayed current context");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );

    await act(async () => {
      harness.replaceWorkspaceCapture();
    });
    let addedSelectionId = "";
    await act(async () => {
      addedSelectionId = harness.addPendingSelection(
        "Selection added and resolved before admission",
        false,
      );
    });
    const review = await openPendingSelectionReview(harness);
    const resolvingRow = review
      .getByText("Selection added and resolved before admission", {
        exact: true,
      })
      .closest("li");
    assert.ok(resolvingRow);
    assert.ok(within(resolvingRow).getByText(/Resolving…/));
    const removedSelection = harness
      .pendingSelections()
      .find(
        (entry) =>
          entry.rawSelection.text === "Selection removed before admission",
      );
    assert.ok(removedSelection);
    await act(async () => {
      harness.completePendingSelection(addedSelectionId);
    });
    assert.equal(within(resolvingRow).queryByText(/Resolving…/), null);
    const removedRow = review
      .getByText("Selection removed before admission", { exact: true })
      .closest("li");
    assert.ok(removedRow);
    fireEvent.click(
      within(removedRow).getByRole("button", {
        name: /^Delete selection \d+$/,
      }),
    );
    assert.equal(
      review.queryByText("Selection removed before admission", { exact: true }),
      null,
    );
    assert.deepEqual(
      harness.pendingSelections().map(({ id }) => id),
      [addedSelectionId],
    );
    assert.deepEqual(
      harness.highlightOwnerRefs(removedSelection.highlightOwner),
      [],
    );

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.command, "submit");
    if (request.command !== "submit") assert.fail("Expected submit");
    assert.deepEqual(request.workspaceState, {
      activeDocumentId: "registration-1",
      openDocumentIds: ["registration-1"],
      pageByDocumentId: { "registration-1": 7 },
    });
    assert.equal(request.selections?.length, 1);
    assert.equal(
      request.selections?.[0]?.text,
      "Selection added and resolved before admission",
    );
    await waitFor(() => {
      assert.deepEqual(harness.pendingSelections(), []);
      assert.equal(
        within(input.closest("form")!).queryByRole("button", {
          name: /^\d+ selections?$/,
        }),
        null,
      );
    }, boundedWait);
    assert.equal(harness.workspaceCaptureCount(), 2);

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(harness.snapshot().controller, [canonicalThreadId]);
  },
);

test(
  "whitespace-only submit without attachments is rejected without initialization or context capture",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const controller = harness.snapshot().controller;
    const localThreadId = harness.snapshot().localThreadId;
    await act(async () => {
      controller.actions.setComposerText(localThreadId, "  \n\t  ");
    });
    fireEvent.submit(input.closest("form")!);
    await act(async () => Promise.resolve());

    assert.equal(
      controller.observation.getThread(localThreadId).composer.text,
      "  \n\t  ",
    );
    assert.equal(harness.createRequests.length, 0);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.deepEqual(harness.pendingSelections(), []);
  },
);

test(
  "pending reader readiness blocks Send and Enter while preserving the draft until readiness converges",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      pendingSelectionText: "Pending reader selection",
      renderChatPanel: true,
      renderToaster: true,
      workspaceCaptureReadiness: "pending",
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    assert.equal(input.closest("form")?.getAttribute("autocomplete"), "off");
    const user = userEvent.setup();
    await user.type(input, "Preserve this draft");
    const send = panel.getByRole("button", { name: "Send" });
    const localThreadId = harness.snapshot().localThreadId;
    const readComposerText = () =>
      harness.snapshot().controller.observation.getThread(localThreadId)
        .composer.text;

    assert.equal(send.hasAttribute("disabled"), true);
    assert.ok(panel.getByText("Preparing reader..."));
    assert.equal(readComposerText(), "Preserve this draft");
    fireEvent.click(send);
    assert.equal(readComposerText(), "Preserve this draft");
    await user.click(input);
    await user.keyboard("{Enter}");
    await act(async () => Promise.resolve());

    assert.match(readComposerText(), /^Preserve this draft/);
    assert.equal(harness.createRequests.length, 0);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.ok(
      (await openPendingSelectionReview(harness)).getByText(
        "Pending reader selection",
        { exact: true },
      ),
    );
    assert.deepEqual(
      harness.pendingSelections().map((entry) => entry.rawSelection.text),
      ["Pending reader selection"],
    );
    assert.equal(
      within(document.body).queryByText("Unable to start this chat."),
      null,
    );

    await act(async () => {
      harness.setWorkspaceCaptureReadiness("ready");
    });
    await waitFor(() => {
      assert.equal(send.hasAttribute("disabled"), false);
      assert.equal(panel.queryByText("Preparing reader..."), null);
    }, boundedWait);

    await user.click(send);
    await waitFor(() => {
      assert.equal(harness.createRequests.length, 1);
      assert.equal(harness.streamBodies.length, 1);
    }, boundedWait);
    assert.equal(harness.workspaceCaptureCount(), 2);
  },
);

test(
  "wrong-scope workspace capture is rejected before transport admission",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Wrong-scope selection",
      renderChatPanel: true,
      workspaceCaptureScope: {
        projectId: projectB,
        threadId: threadA,
      },
    });
    await waitForRemoteThread(harness, threadA);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const user = userEvent.setup();
    await user.type(input, "Reject mismatched workspace");
    await user.click(panel.getByRole("button", { name: "Send" }));
    await act(async () => Promise.resolve());

    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.deepEqual(harness.streamBodies, []);
    assert.deepEqual(harness.postThreadIds, []);
    assert.ok(
      (await openPendingSelectionReview(harness)).getByText(
        "Wrong-scope selection",
        { exact: true },
      ),
    );
    assert.deepEqual(
      harness.pendingSelections().map((entry) => entry.rawSelection.text),
      ["Wrong-scope selection"],
    );
  },
);

test(
  "retry after draft initialization failure captures only the then-current context",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      failInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Selection retained across initialization",
      renderChatPanel: true,
      workspaceStateForCapture: (captureNumber) => ({
        activeDocumentId: `capture-${captureNumber}`,
        openDocumentIds: [`capture-${captureNumber}`],
        pageByDocumentId: { [`capture-${captureNumber}`]: captureNumber },
      }),
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    assert.ok(
      (await openPendingSelectionReview(harness)).getByText(
        "Selection retained across initialization",
        { exact: true },
      ),
    );
    await userEvent.setup().type(input, "First initialization attempt");

    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(() => {
      assert.equal(harness.createRequests.length, 1);
      assert.equal(
        harness.events.some((event) => event.startsWith("create:")),
        true,
      );
    }, boundedWait);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const draft = harness.snapshot();
    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.equal(harness.streamBodies.length, 0);
    assert.deepEqual(
      draft.controller.observation.getThread(draft.localThreadId).composer
        .runConfig,
      {},
    );
    assert.equal(
      draft.controller.observation.getThread(draft.localThreadId).composer.text,
      "First initialization attempt",
    );
    assert.ok(
      (await openPendingSelectionReview(harness)).getByText(
        "Selection retained across initialization",
        { exact: true },
      ),
    );
    assert.deepEqual(
      harness.pendingSelections().map((entry) => entry.rawSelection.text),
      ["Selection retained across initialization"],
    );

    await userEvent.setup().clear(input);
    await userEvent.setup().type(input, "Retry with current context");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    assert.equal(harness.createRequests.length, 2);
    assert.equal(
      harness.createRequests[0]?.threadId,
      harness.createRequests[1]?.threadId,
    );
    assert.equal(
      harness.createRequests[0]?.idempotencyKey,
      harness.createRequests[1]?.idempotencyKey,
    );
    assert.deepEqual(
      harness.createRequests[1]?.body,
      harness.createRequests[0]?.body,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.command, "submit");
    if (request.command !== "submit") assert.fail("Expected submit");
    assert.equal(harness.workspaceCaptureCount(), 2);
    assert.deepEqual(request.workspaceState, {
      activeDocumentId: "capture-2",
      openDocumentIds: ["capture-2"],
      pageByDocumentId: { "capture-2": 2 },
    });
    assert.equal(
      request.selections?.[0]?.text,
      "Selection retained across initialization",
    );
    assert.match(request.text, /Retry with current context$/);
    await waitFor(() => {
      assert.deepEqual(harness.pendingSelections(), []);
      assert.equal(
        within(input.closest("form")!).queryByRole("button", {
          name: /^\d+ selections?$/,
        }),
        null,
      );
    }, boundedWait);

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.controller, [canonicalThreadId]);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
