import { expect, test } from "./fixtures/test";
import { API_ORIGIN, fulfillJson } from "./fixtures/api-core";
import { selectText } from "./fixtures/text-selection";
import {
  PROJECT_ALPHA_ID,
  THREAD_FIRST_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";
import {
  openSelectedProjectDetail,
  openProjectDocumentsView,
} from "./fixtures/workspace-persistence/projects-documents";

const artifact = {
  id: "aaaaaaaa-aaaa-4aaa-8aaa-000000000001",
  project_id: PROJECT_ALPHA_ID,
  filename: "notes.md",
  title: "Reading notes",
  created_at: "2026-09-11T12:00:00Z",
  updated_at: "2026-09-11T12:00:00Z",
};
const quote = "Inspect bold Unicode 🧮 carefully";

test("artifact quotations survive reload, reopen for editing, and send as immutable attachments", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page, {
    includeThreadRead: true,
  });
  let currentArtifact = {
    ...artifact,
    content: `# Reading notes\n\nInspect **bold Unicode 🧮** carefully beside $x^2$.\n\n${quote} again.`,
    citation_parts: [],
  };
  await page.route(
    `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
    async (route) => {
      const url = new URL(route.request().url());
      await fulfillJson(
        route,
        url.pathname.endsWith(`/${artifact.id}`)
          ? currentArtifact
          : { items: [artifact], next_cursor: null },
      );
    },
  );
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await openSelectedProjectDetail(page, "Alpha Project");
  await openProjectDocumentsView(page, "Alpha Project");
  await page
    .getByRole("button", { name: "Open Reading notes", exact: true })
    .click();
  const viewer = page.getByTestId("artifact-viewer");
  const body = viewer.locator("[data-chat-annotation-source]");
  await expect(body.locator(".markdown-content")).toBeVisible();
  await selectText(page, body, quote);
  await viewer
    .getByRole("button", { name: "Add to context", exact: true })
    .click();
  const editor = page.getByPlaceholder("Add optional comment");
  await expect(editor).toBeFocused();
  await editor.fill("Explain this step");
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await expect(
    viewer.getByRole("button", {
      name: "Edit artifact annotation 1",
      exact: true,
    }),
  ).toBeVisible();
  await expect(
    viewer.locator("[data-chat-annotation-highlights] path"),
  ).not.toHaveAttribute("d", "");

  await selectText(page, body, quote, 1);
  await viewer
    .getByRole("button", { name: "Add to context", exact: true })
    .click();
  await editor.fill("An unfinished second comment");
  await page
    .getByRole("button", { name: "Close notes.md", exact: true })
    .click();
  await expect(editor).toHaveCount(0);
  await page
    .getByRole("button", { name: "2 artifact annotations", exact: true })
    .click();
  await page
    .getByRole("button", {
      name: "Edit artifact annotation 2 comment",
      exact: true,
    })
    .click();
  await expect(editor).toHaveValue("An unfinished second comment");
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await page
    .getByRole("button", { name: "2 artifact annotations", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Delete artifact annotation 2", exact: true })
    .click();
  await page.keyboard.press("Escape");
  await expect(
    viewer.getByRole("button", {
      name: "Edit artifact annotation 2",
      exact: true,
    }),
  ).toHaveCount(0);

  await page.reload();
  const badge = page.getByRole("button", {
    name: "1 artifact annotation",
    exact: true,
  });
  await expect(badge).toBeVisible();
  await badge.click();
  await expect(
    page.getByText("Explain this step", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", {
      name: "Edit artifact annotation 1 comment",
      exact: true,
    })
    .click();
  await expect(viewer).toBeVisible();
  await expect(editor).toHaveValue("Explain this step");
  await editor.fill("Explain the bold step");
  await page.getByRole("button", { name: "Save comment", exact: true }).click();

  // A newer file must not inherit the old version's highlight, even when its
  // visible words are unchanged. The quotation remains editable in review.
  currentArtifact = { ...currentArtifact, updated_at: "2026-09-11T13:00:00Z" };
  await page.reload();
  await badge.click();
  await page
    .getByRole("button", {
      name: "Edit artifact annotation 1 comment",
      exact: true,
    })
    .click();
  await expect(viewer.locator(".markdown-content")).toBeVisible();
  await expect(
    viewer.getByRole("button", {
      name: "Edit artifact annotation 1",
      exact: true,
    }),
  ).toHaveCount(0);
  await expect(editor).toHaveValue("Explain the bold step");
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  // Also submit a quote from the current version, whose marker is still visible.
  // Sending must retire that marker instead of turning it into a thread link.
  await selectText(page, body, `${quote} again.`);
  await viewer
    .getByRole("button", { name: "Add to context", exact: true })
    .click();
  await page.keyboard.press("Escape");
  await expect(
    viewer.getByRole("button", {
      name: "Edit artifact annotation 2",
      exact: true,
    }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    command: "submit",
    text: "",
    chat_annotations: [
      {
        source_role: "artifact",
        source_artifact_id: artifact.id,
        source_filename: "notes.md",
        source_updated_at: artifact.updated_at,
        selected_text: quote,
        comment: "Explain the bold step",
        locator: { body_index: 0 },
      },
      {
        source_role: "artifact",
        source_artifact_id: artifact.id,
        source_filename: "notes.md",
        source_updated_at: currentArtifact.updated_at,
        selected_text: `${quote} again.`,
        locator: { body_index: 0 },
      },
    ],
  });
  await expect(
    page.getByRole("button", { name: "Stop", exact: true }),
  ).toHaveCount(0);
  await expect(viewer.locator("[data-chat-annotation-id]")).toHaveCount(0);
  await expect(
    viewer.locator("[data-chat-annotation-highlights] path"),
  ).toHaveAttribute("d", "");
  await page
    .getByRole("button", { name: "2 artifact annotations", exact: true })
    .click();
  await expect(
    page
      .getByLabel("2 artifact annotations review")
      .getByText(quote, { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Explain the bold step", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", {
      name: "Delete artifact annotation 1",
      exact: true,
    }),
  ).toHaveCount(0);
});
