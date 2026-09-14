import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, render } from "@testing-library/react";

import { chatHistoryPageIngressSchema } from "@/lib/chat/history-ingress";
import { validatedAssistantHistoryToPdfChatParts } from "@/lib/chat/metadata";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import {
  WorkspaceArtifactProvider,
  useWorkspaceArtifact,
} from "@/sections/workspace/workspace-artifact-context";
import { AssistantMessageContent } from "./ai";

const projectId = "00000000-0000-4000-8000-000000000010";
const artifactId = "00000000-0000-4000-8000-000000000020";

function SelectedArtifact() {
  const { selectedArtifact } = useWorkspaceArtifact();
  return <output>{selectedArtifact?.artifactId ?? "No artifact open"}</output>;
}

test("history and fork receipts render an action without model text and open the current artifact identity", async () => {
  const page = chatHistoryPageIngressSchema.parse({
    canonical_revision: 1,
    has_more: false,
    next_cursor: null,
    messages: [
      {
        id: "00000000-0000-4000-8000-000000000001",
        role: "ai",
        parts: [
          {
            id: "write-tool",
            type: "tool-write_file",
            state: "output-available",
            toolCallId: "write-1",
            input: { summary: "/notes/summary.md" },
            title: "Saving notes",
          },
          {
            id: "saved-result",
            type: "data-saved-artifact-result",
            data: {
              toolCallId: "write-1",
              project_id: projectId,
              artifact_id: artifactId,
              filename: "summary.md",
              title: "Summary",
              updated_at: "2026-09-11T12:00:00Z",
            },
          },
        ],
      },
    ],
  });
  const restored = page.messages[0];
  assert.equal(restored.role, "ai");
  if (restored.role !== "ai") throw new Error("Expected assistant history");
  const parts = validatedAssistantHistoryToPdfChatParts(restored);
  const view = render(
    <WorkspaceArtifactProvider projectId={projectId}>
      <PdfViewerHighlightContext.Provider
        value={{
          clearTransientHighlightOwner: () => true,
          navigateBackendDocumentRegions: async () => ({
            status: "applied" as const,
            viewerDocumentId: "viewer-test",
          }),
          highlightBackendDocumentRegions: async () => true,
          reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
        }}
      >
        <AssistantMessageContent
          message={{
            id: "forked-assistant",
            role: "assistant",
            parts,
          }}
        />
        <SelectedArtifact />
      </PdfViewerHighlightContext.Provider>
    </WorkspaceArtifactProvider>,
  );
  const open = view.getByRole("button", {
    name: "Open saved artifact: Summary",
  });
  assert.ok(open.closest("details"));
  assert.ok(view.getByText("Work details"));
  assert.ok(view.getByText("Saved · summary.md"));
  await act(async () => {
    fireEvent.click(open);
  });
  assert.ok(view.getByText(artifactId));
});
