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

test.describe("deleted artifact quotations", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          message:
            "Failed to load resource: the server responded with a status of 404",
          urlPath: `/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts/${artifact.id}`,
        },
      ],
    },
  });

  test("deleting a source hides its markers while its quotation remains editable and sendable after reload", async ({
    page,
  }) => {
    const log = await setupSidebarWorkflowMocks(page, {
      includeThreadRead: true,
    });
    let deleted = false;
    let missingReads = 0;
    await page.route(
      `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
      async (route) => {
        if (
          !new URL(route.request().url()).pathname.endsWith(`/${artifact.id}`)
        ) {
          await fulfillJson(route, {
            items: deleted ? [] : [artifact],
            next_cursor: null,
          });
        } else if (route.request().method() === "DELETE") {
          deleted = true;
          await route.fulfill({ status: 204 });
        } else if (deleted) {
          missingReads += 1;
          await fulfillJson(
            route,
            {
              error: {
                code: "project_artifact_not_found",
                message: "Project artifact not found.",
                request_id: "deleted-source-test",
              },
            },
            404,
          );
        } else {
          await fulfillJson(route, {
            ...artifact,
            content: `# Notes\n\n${quote}.`,
            citation_parts: [],
          });
        }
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
    await editor.fill("Keep this quotation");
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    const marker = page.getByRole("button", {
      name: "Edit artifact annotation 1",
      exact: true,
    });
    await expect(marker).toBeVisible();

    await page
      .getByRole("button", { name: "Artifact actions for Reading notes" })
      .click();
    await page.getByRole("menuitem", { name: "Remove", exact: true }).click();
    await page
      .getByRole("dialog", { name: "Remove artifact?" })
      .getByRole("button", { name: "Remove", exact: true })
      .click();
    await expect(viewer).toHaveCount(0);
    await expect(marker).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Close notes.md", exact: true }),
    ).toHaveCount(0);

    const badge = page.getByRole("button", {
      name: "1 artifact annotation",
      exact: true,
    });
    const pencil = page.getByRole("button", {
      name: "Edit artifact annotation 1 comment",
      exact: true,
    });
    const review = page.getByLabel("1 artifact annotation review", {
      exact: true,
    });
    await badge.click();
    await expect(review.getByText(quote, { exact: true })).toBeVisible();
    await pencil.click();
    await expect(editor).toHaveValue("Keep this quotation");
    await expect(viewer).toHaveCount(0);
    await editor.fill("Still editable after deletion");
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    expect(missingReads).toBe(0);

    await page.reload();
    await badge.click();
    await pencil.click();
    await expect.poll(() => missingReads).toBe(1);
    await expect(viewer).toHaveCount(0);
    await expect(marker).toHaveCount(0);
    await expect(page.getByText("Could not load this artifact.")).toHaveCount(
      0,
    );
    await expect(editor).toHaveValue("Still editable after deletion");
    await editor.fill("Send the preserved quotation");
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect.poll(() => log.startBodies.length).toBe(1);
    expect(log.startBodies[0]).toMatchObject({
      command: "submit",
      text: "",
      chat_annotations: [
        {
          source_role: "artifact",
          source_artifact_id: artifact.id,
          source_filename: artifact.filename,
          source_updated_at: artifact.updated_at,
          selected_text: quote,
          comment: "Send the preserved quotation",
        },
      ],
    });
    await expect(
      page.getByRole("button", { name: "Stop", exact: true }),
    ).toHaveCount(0);
    await badge.click();
    await expect(review.getByText(quote, { exact: true })).toBeVisible();
    await expect(
      review.getByText("Send the preserved quotation", { exact: true }),
    ).toBeVisible();
    await expect(pencil).toHaveCount(0);
  });
});

test.describe("artifact source availability", () => {
  test.use({
    expectedBrowserErrors: {
      entries: Array.from({ length: 4 }, () => ({
        message:
          "Failed to load resource: the server responded with a status of 503",
        urlPath: `/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts/${artifact.id}`,
      })),
    },
  });
  test("saved artifact comments open during failed or pending cold loads and keep editor ownership", async ({
    page,
  }) => {
    test.setTimeout(60_000);
    await setupSidebarWorkflowMocks(page, { includeThreadRead: true });
    let mode: "ready" | "failed" | "pending" = "ready";
    let release: (() => void) | undefined;
    let loaded = 0;
    const response = {
      ...artifact,
      content: `# Reading notes\n\n${quote}.`,
      citation_parts: [],
    };
    await page.route(
      `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
      async (route) => {
        if (
          !new URL(route.request().url()).pathname.endsWith(`/${artifact.id}`)
        ) {
          await fulfillJson(route, { items: [artifact], next_cursor: null });
          return;
        }
        if (mode === "failed") {
          await fulfillJson(
            route,
            { detail: "Artifact temporarily unavailable" },
            503,
          );
          return;
        }
        if (mode === "pending")
          await new Promise<void>((resolve) => {
            release = resolve;
          });
        await fulfillJson(route, response);
        loaded += 1;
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
    await editor.fill("Saved source-independent comment");
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    const badge = page.getByRole("button", {
      name: "1 artifact annotation",
      exact: true,
    });
    const pencil = page.getByRole("button", {
      name: "Edit artifact annotation 1 comment",
      exact: true,
    });
    mode = "failed";
    await page.reload();
    await badge.click();
    await expect(page.getByText(quote, { exact: true })).toBeVisible();
    await pencil.click();
    await expect(viewer.getByText("Could not load this artifact.")).toBeVisible(
      { timeout: 15_000 },
    );
    await expect(editor).toHaveValue("Saved source-independent comment");
    await editor.fill("Edited despite failed source");
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();

    mode = "pending";
    await page.reload();
    await badge.click();
    await pencil.click();
    await expect(viewer.getByText("Loading artifact…")).toBeVisible();
    await expect(editor).toHaveValue("Edited despite failed source");
    await editor.fill("Newer buffer while source waits");
    const editorNode = await editor.elementHandle();
    release!();
    await expect(viewer.locator(".markdown-content")).toBeVisible();
    await expect(editor).toHaveValue("Newer buffer while source waits");
    await expect(editor).toBeFocused();
    expect(await editorNode!.evaluate((element) => element.isConnected)).toBe(
      true,
    );
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    await expect(editor).toHaveCount(0);

    // With a matching visible source, review navigation anchors in that pane.
    await badge.click();
    await pencil.click();
    await expect(editor).toBeFocused();
    const sourceEditorBox = (await editor.boundingBox())!;
    const viewerBox = (await viewer.boundingBox())!;
    expect(sourceEditorBox.x).toBeGreaterThanOrEqual(viewerBox.x);
    expect(sourceEditorBox.x + sourceEditorBox.width).toBeLessThanOrEqual(
      viewerBox.x + viewerBox.width,
    );
    await page.keyboard.press("Escape");
    await expect(editor).toHaveCount(0);

    // Dismissing the saved editor and leaving the project ends its ownership,
    // even if its old source request subsequently completes.
    await page.reload();
    release = undefined;
    await badge.click();
    await pencil.click();
    await expect(editor).toHaveValue("Newer buffer while source waits");
    await page.keyboard.press("Escape");
    await expect(editor).toHaveCount(0);
    await openSelectedProjectDetail(page, "Beta Project");
    const previousLoads = loaded;
    await expect.poll(() => Boolean(release)).toBe(true);
    release!();
    await expect.poll(() => loaded).toBe(previousLoads + 1);
    await expect(editor).toHaveCount(0);
    await expect(viewer).toHaveCount(0);
  });
});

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

  // A changed file must not inherit the old version's range. The stored
  // quotation remains editable in review.
  currentArtifact = {
    ...currentArtifact,
    updated_at: "2026-09-11T13:00:00Z",
    content: `# Reading notes\n\nThe original paragraph has changed.\n\n${quote} again.`,
  };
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
