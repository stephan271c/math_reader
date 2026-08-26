import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import type {
  APIRequestContext,
  Request as PlaywrightRequest,
} from "@playwright/test";

import { expect, test } from "./fixtures/test";
import { samplePdfBase64 } from "./fixtures/sidebar-workflow";

const API_ORIGIN = process.env.PLAYWRIGHT_API_ORIGIN ?? "http://127.0.0.1:8100";
const NORMALIZED_API_ORIGIN = new URL(API_ORIGIN).origin;
const HOSTILE_ORIGIN_SENTINEL = "navigation-controlled-backend-sentinel";

type SeededWorkspace = Readonly<{
  document: Readonly<{ id: string; name: string }>;
  project: Readonly<{ id: string; name: string }>;
  thread: Readonly<{ id: string; name: string }>;
}>;

async function seedWorkspace(
  request: APIRequestContext,
  label: string,
): Promise<SeededWorkspace> {
  const projectName = `${label} Project ${randomUUID()}`;
  const documentName = `${label} Document ${randomUUID()}.pdf`;
  const threadName = `${label} Thread ${randomUUID()}`;
  const created = await request.post(`${API_ORIGIN}/api/v1/projects`, {
    data: { name: projectName },
  });
  expect(created.status()).toBe(201);
  const project = (await created.json()) as { id: string };
  const uploaded = await request.post(
    `${API_ORIGIN}/api/v1/projects/${project.id}/documents/upload`,
    {
      multipart: {
        file: {
          buffer: Buffer.from(samplePdfBase64, "base64"),
          mimeType: "application/pdf",
          name: documentName,
        },
      },
    },
  );
  expect(uploaded.status()).toBe(201);
  const document = (await uploaded.json()) as { id: string };
  const threadResponse = await request.post(
    `${API_ORIGIN}/api/v1/projects/${project.id}/chat/threads`,
    {
      data: {
        title: threadName,
        workspaceState: {
          activeDocumentId: document.id,
          openDocumentIds: [document.id],
          pageByDocumentId: { [document.id]: 1 },
        },
      },
      headers: { "Idempotency-Key": randomUUID() },
    },
  );
  expect(threadResponse.ok()).toBe(true);
  const thread = (await threadResponse.json()) as { id: string };
  return {
    document: { id: document.id, name: documentName },
    project: { id: project.id, name: projectName },
    thread: { id: thread.id, name: threadName },
  };
}

async function startContactProbe(): Promise<{
  close: () => Promise<void>;
  contactCount: () => number;
  origin: string;
}> {
  let contacts = 0;
  const server = createServer((_request, response) => {
    contacts += 1;
    response.writeHead(204);
    response.end();
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address() as AddressInfo;
  return {
    close: () => closeServer(server),
    contactCount: () => contacts,
    origin: `http://127.0.0.1:${address.port}`,
  };
}

async function closeServer(server: Server): Promise<void> {
  if (!server.listening) return;
  await new Promise<void>((resolve, reject) => {
    server.close((error) => (error ? reject(error) : resolve()));
  });
}

test("server-prefetched projects hydrate once without mismatch", async ({
  baseURL,
  page,
  request,
}) => {
  const workspace = await seedWorkspace(request, "SSR");
  const target = `/?projectId=${workspace.project.id}`;

  const serverResponse = await request.get(new URL(target, baseURL).href);
  expect(serverResponse.status()).toBe(200);
  const serverHtml = await serverResponse.text();
  expect(serverHtml).toContain(workspace.project.name);
  expect(serverHtml).toContain(workspace.document.name);
  expect(serverHtml).toContain(workspace.thread.name);

  const hydrationErrors: string[] = [];
  const browserInventoryRequests: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error" && /hydration/i.test(message.text())) {
      hydrationErrors.push(message.text());
    }
  });
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (
      request.method() === "GET" &&
      url.origin === NORMALIZED_API_ORIGIN &&
      (url.pathname === "/api/v1/projects" ||
        url.pathname === `/api/v1/projects/${workspace.project.id}/documents` ||
        url.pathname ===
          `/api/v1/projects/${workspace.project.id}/chat/threads`)
    ) {
      browserInventoryRequests.push(`${url.pathname}${url.search}`);
    }
  });
  await page.goto(target);
  await expect(
    page.getByRole("button", { exact: true, name: workspace.project.name }),
  ).toHaveCount(1);
  expect(browserInventoryRequests).toEqual([]);
  expect(hydrationErrors).toEqual([]);
});

test("a legacy navigation API origin is ignored by production SSR and hydration", async ({
  baseURL,
  page,
  request,
}) => {
  const workspace = await seedWorkspace(request, "Legacy origin");
  const probe = await startContactProbe();
  const legacyApiUrl = `${probe.origin}/${HOSTILE_ORIGIN_SENTINEL}`;
  const targetSearch = new URLSearchParams({
    apiUrl: legacyApiUrl,
    documentIds: workspace.document.id,
    projectId: workspace.project.id,
    threadId: workspace.thread.id,
  });
  const target = `/?${targetSearch}`;
  const suppliedOriginRequests: string[] = [];
  const configuredSelectionRequests: string[] = [];
  const recordBrowserRequest = (browserRequest: PlaywrightRequest) => {
    const url = new URL(browserRequest.url());
    if (url.origin === probe.origin) {
      suppliedOriginRequests.push(browserRequest.url());
    }
    if (
      browserRequest.method() === "GET" &&
      url.origin === NORMALIZED_API_ORIGIN &&
      (url.pathname === `/api/v1/chat/threads/${workspace.thread.id}` ||
        url.pathname === `/api/v1/documents/${workspace.document.id}/pdf`)
    ) {
      configuredSelectionRequests.push(url.pathname);
    }
  };
  page.on("request", recordBrowserRequest);

  try {
    const serverResponse = await request.get(new URL(target, baseURL).href);
    expect(serverResponse.status()).toBe(200);
    const serverHtml = await serverResponse.text();
    expect(serverHtml).toContain(workspace.project.name);
    expect(serverHtml).toContain(workspace.document.name);
    expect(serverHtml).toContain(workspace.thread.name);
    expect(serverHtml).not.toContain(HOSTILE_ORIGIN_SENTINEL);
    expect(probe.contactCount()).toBe(0);

    await page.goto(target);
    await expect
      .poll(() => new URL(page.url()).searchParams.has("apiUrl"))
      .toBe(false);
    const canonicalUrl = new URL(page.url());
    expect(canonicalUrl.searchParams.get("projectId")).toBe(
      workspace.project.id,
    );
    expect(canonicalUrl.searchParams.get("documentIds")).toBe(
      workspace.document.id,
    );
    expect(canonicalUrl.searchParams.get("threadId")).toBe(workspace.thread.id);

    await expect(
      page.getByRole("button", {
        exact: true,
        name: workspace.project.name,
      }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Document Menu" }),
    ).toBeVisible();
    await expect
      .poll(() => configuredSelectionRequests)
      .toEqual(
        expect.arrayContaining([
          `/api/v1/chat/threads/${workspace.thread.id}`,
          `/api/v1/documents/${workspace.document.id}/pdf`,
        ]),
      );
    expect(await page.content()).not.toContain(HOSTILE_ORIGIN_SENTINEL);
    expect(suppliedOriginRequests).toEqual([]);
    expect(probe.contactCount()).toBe(0);
  } finally {
    page.off("request", recordBrowserRequest);
    await probe.close();
  }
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
  const frontendPdfRequests: string[] = [];
  page.on("request", (request) => {
    if (/\/api\/documents\/[^/]+\/pdf(?:\?|$)/.test(request.url())) {
      frontendPdfRequests.push(request.url());
    }
  });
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

  const directPdfRequest = page.waitForRequest((request) => {
    const url = new URL(request.url());
    return (
      url.origin === NORMALIZED_API_ORIGIN &&
      /^\/api\/v1\/documents\/[^/]+\/pdf$/.test(url.pathname)
    );
  });
  await page.reload();
  const requestedPdfUrl = new URL((await directPdfRequest).url());
  expect(requestedPdfUrl.origin).toBe(NORMALIZED_API_ORIGIN);
  expect(requestedPdfUrl.pathname).toMatch(
    /^\/api\/v1\/documents\/[^/]+\/pdf$/,
  );
  expect(frontendPdfRequests).toEqual([]);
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
