import { randomUUID } from "node:crypto";

import { expect, test } from "./fixtures/test";
import { samplePdfBase64 } from "./fixtures/sidebar-workflow";

const API_ORIGIN = process.env.PLAYWRIGHT_API_ORIGIN ?? "http://127.0.0.1:8100";

test("server-prefetched projects hydrate once without mismatch", async ({
  baseURL,
  page,
  request,
}) => {
  const projectName = `SSR Project ${randomUUID()}`;
  const created = await request.post(`${API_ORIGIN}/api/v1/projects`, {
    data: { name: projectName },
  });
  expect(created.status()).toBe(201);
  const project = (await created.json()) as { id: string };
  const target = `/?projectId=${project.id}`;

  const serverResponse = await request.get(new URL(target, baseURL).href);
  expect(serverResponse.status()).toBe(200);
  expect(await serverResponse.text()).toContain(projectName);

  await page.goto(target);
  await expect(
    page.getByRole("button", { exact: true, name: projectName }),
  ).toHaveCount(1);
});

test("real project, document upload, and chat stream survive canonical reload", async ({
  page,
  request,
}) => {
  const projectName = `Full Stack Project ${randomUUID()}`;
  const question = "Does the real backend stream this question?";
  await page.goto("/");

  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create project" }).click();
  const projectButton = page.getByRole("button", {
    exact: true,
    name: projectName,
  });
  await expect(projectButton).toBeVisible();

  await projectButton.hover();
  await page.getByLabel(`New thread in ${projectName}`).click();
  await page.getByRole("button", { name: "Documents" }).click();
  const fileChooserPromise = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Upload PDF" }).click();
  const fileChooser = await fileChooserPromise;
  await fileChooser.setFiles({
    buffer: Buffer.from(samplePdfBase64, "base64"),
    mimeType: "application/pdf",
    name: "full-stack.pdf",
  });
  await expect(
    page.getByText("full-stack.pdf", { exact: true }).first(),
  ).toBeVisible();

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill(question);
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByText(question, { exact: true })).toHaveCount(1);
  await expect(
    page.getByText(`Echo: ${question}`, { exact: true }),
  ).toHaveCount(1);
  await expect(page).toHaveURL(/projectId=[0-9a-f-]+/);
  await expect(page).toHaveURL(/threadId=[0-9a-f-]+/);

  await page.reload();
  await expect(page.getByText(question, { exact: true })).toHaveCount(1);
  await expect(
    page.getByText(`Echo: ${question}`, { exact: true }),
  ).toHaveCount(1);
  await expect(
    page.getByRole("button", { name: "Document Menu" }),
  ).toBeVisible();

  const projectId = new URL(page.url()).searchParams.get("projectId");
  expect(projectId).not.toBeNull();
  const documents = await request.get(
    `${API_ORIGIN}/api/v1/projects/${projectId}/documents`,
  );
  expect(documents.status()).toBe(200);
  expect(
    (await documents.json()) as { items: Array<{ title: string }> },
  ).toMatchObject({ items: [{ title: "full-stack.pdf" }] });
});
