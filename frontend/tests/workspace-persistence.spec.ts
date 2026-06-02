import { expect, test, type Page, type Route } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../src/lib/backend-api";

const API_ORIGIN = "http://localhost:8000";
const WORKSPACE_STORAGE_KEY = "math-reader:workspace-state";

const corsHeaders = {
  "access-control-allow-headers": "content-type",
  "access-control-allow-methods": "GET,POST,PATCH,DELETE,OPTIONS",
  "access-control-allow-origin": "*",
};

type RequestLog = {
  documentPdfRequests: string[];
};

type WorkspaceProjectState = {
  activeDocumentId: string | null;
  openDocumentIds: string[];
  pageByDocumentId: Record<string, number>;
  updatedAt: string;
};

type WorkspaceState = {
  activeProjectId: string | null;
  projects: Record<string, WorkspaceProjectState>;
};

type ProbeState = {
  activeDocumentId: string | null;
  currentPages: Record<string, number>;
  openDocumentIds: string[];
  projectId: string;
};

declare global {
  interface Window {
    __mathReaderSetDocumentPage?: (
      documentId: string,
      pageNumber: number,
    ) => void;
    __mathReaderReportDocumentPage?: (
      documentId: string,
      pageNumber: number,
    ) => void;
  }
}

const now = "2026-06-01T12:00:00.000Z";

const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
const PROJECT_MISSING_ID = "11111111-1111-4111-8111-111111111199";

const DOC_ALPHA_FIRST_ID = "22222222-2222-4222-8222-222222222221";
const DOC_ALPHA_SECOND_ID = "22222222-2222-4222-8222-222222222222";
const DOC_BETA_ONLY_ID = "22222222-2222-4222-8222-222222222223";
const DOC_MISSING_ID = "22222222-2222-4222-8222-222222222299";
const LOCAL_ONLY_DOCUMENT_ID = "local-temp-id";

const projects: ProjectRead[] = [
  { id: PROJECT_BETA_ID, name: "Beta Newest Project" },
  { id: PROJECT_ALPHA_ID, name: "Alpha Persisted Project" },
];

function documentFixture(
  id: string,
  title: string,
  projectId: string,
): DocumentRead {
  return {
    checksum_sha256: `${id}-sha256`,
    content_type: "application/pdf",
    created_at: now,
    file_size: 2048,
    id,
    original_filename: `${title}.pdf`,
    processing_progress: null,
    project_ids: [projectId],
    status: "indexed",
    title,
    updated_at: now,
  };
}

function documentsByProject(): Partial<Record<string, DocumentRead[]>> {
  return {
    [PROJECT_ALPHA_ID]: [
      documentFixture(
        DOC_ALPHA_FIRST_ID,
        "Alpha First Paper",
        PROJECT_ALPHA_ID,
      ),
      documentFixture(
        DOC_ALPHA_SECOND_ID,
        "Alpha Second Paper",
        PROJECT_ALPHA_ID,
      ),
    ],
    [PROJECT_BETA_ID]: [
      documentFixture(DOC_BETA_ONLY_ID, "Beta Only Paper", PROJECT_BETA_ID),
    ],
  };
}

function persistedProjectAWorkspace(): WorkspaceState {
  return {
    activeProjectId: PROJECT_ALPHA_ID,
    projects: {
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
        activeDocumentId: DOC_ALPHA_SECOND_ID,
        pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 2 },
        updatedAt: now,
      },
    },
  };
}

function createTwoPagePdfBuffer(): Buffer {
  const pageOneStream = "BT /F1 24 Tf 72 720 Td (Alpha page 1) Tj ET\n";
  const pageTwoStream = "BT /F1 24 Tf 72 720 Td (Alpha page 2) Tj ET\n";
  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n",
    `4 0 obj\n<< /Length ${Buffer.byteLength(pageOneStream, "ascii")} >>\nstream\n${pageOneStream}endstream\nendobj\n`,
    "5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n",
    `6 0 obj\n<< /Length ${Buffer.byteLength(pageTwoStream, "ascii")} >>\nstream\n${pageTwoStream}endstream\nendobj\n`,
    "7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
  ];

  let pdf = "%PDF-1.4\n";
  const offsets = [0];
  for (const object of objects) {
    offsets.push(Buffer.byteLength(pdf, "ascii"));
    pdf += object;
  }

  const xrefStart = Buffer.byteLength(pdf, "ascii");
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += "0000000000 65535 f \n";
  for (const offset of offsets.slice(1)) {
    pdf += `${String(offset).padStart(10, "0")} 00000 n \n`;
  }
  pdf += `trailer\n<< /Root 1 0 R /Size ${objects.length + 1} >>\n`;
  pdf += `startxref\n${xrefStart}\n%%EOF\n`;

  return Buffer.from(pdf, "ascii");
}

async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    body: JSON.stringify(body),
    headers: {
      ...corsHeaders,
      "content-type": "application/json",
    },
    status,
  });
}

function errorResponse(code: string, message: string) {
  return {
    error: {
      code,
      details: {},
      message,
      request_id: "playwright-mock-request",
    },
  };
}

async function fulfillNoContent(route: Route) {
  await route.fulfill({
    body: "",
    headers: corsHeaders,
    status: 204,
  });
}

async function setupMockApi(page: Page): Promise<RequestLog> {
  const documents = documentsByProject();
  const validDocumentIds = new Set(
    Object.values(documents).flatMap((projectDocuments) =>
      (projectDocuments ?? []).map((document) => document.id),
    ),
  );
  const pdfBuffer = createTwoPagePdfBuffer();
  const log: RequestLog = {
    documentPdfRequests: [],
  };

  await page.route(`${API_ORIGIN}/api/v1/**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    const path = url.pathname;

    if (method === "OPTIONS") {
      await fulfillNoContent(route);
      return;
    }

    if (path === "/api/v1/projects" && method === "GET") {
      await fulfillJson(route, projects);
      return;
    }

    const documentsMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/documents$/,
    );
    if (documentsMatch && method === "GET") {
      const projectDocuments = documents[documentsMatch[1]];
      if (!projectDocuments) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      await fulfillJson(route, projectDocuments);
      return;
    }

    const threadsMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
    );
    if (threadsMatch && method === "GET") {
      if (!documents[threadsMatch[1]]) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      await fulfillJson(route, []);
      return;
    }

    const pdfMatch = path.match(/^\/api\/v1\/documents\/([^/]+)\/pdf$/);
    if (pdfMatch && method === "GET") {
      const documentId = pdfMatch[1];
      log.documentPdfRequests.push(documentId);
      if (!validDocumentIds.has(documentId)) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      await route.fulfill({
        body: pdfBuffer,
        headers: {
          ...corsHeaders,
          "content-type": "application/pdf",
        },
        status: 200,
      });
      return;
    }

    const chatAnchorsMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/chat-anchors$/,
    );
    if (chatAnchorsMatch && method === "GET") {
      if (!validDocumentIds.has(chatAnchorsMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      await fulfillJson(route, []);
      return;
    }

    await fulfillJson(route, { detail: `Unhandled ${method} ${path}` }, 500);
  });

  return log;
}

async function seedWorkspaceState(page: Page, state: unknown) {
  await page.addInitScript(
    ({ key, workspaceState }) => {
      window.localStorage.setItem(
        key,
        JSON.stringify({ state: workspaceState, version: 1 }),
      );
    },
    { key: WORKSPACE_STORAGE_KEY, workspaceState: state },
  );
}

async function writeWorkspaceState(page: Page, state: unknown) {
  await page.evaluate(
    ({ key, workspaceState }) => {
      window.localStorage.setItem(
        key,
        JSON.stringify({ state: workspaceState, version: 1 }),
      );
    },
    { key: WORKSPACE_STORAGE_KEY, workspaceState: state },
  );
}

async function readWorkspaceState(page: Page): Promise<WorkspaceState | null> {
  return page.evaluate((key) => {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw).state : null;
  }, WORKSPACE_STORAGE_KEY);
}

async function readProbeState(page: Page): Promise<ProbeState> {
  await expect(page.getByTestId("workspace-probe")).toHaveCount(1);
  return page.getByTestId("workspace-probe").evaluate((element) => {
    const currentPagesRaw = element.getAttribute("data-current-pages") ?? "{}";
    return {
      activeDocumentId: element.getAttribute("data-active-document-id") || null,
      currentPages: JSON.parse(currentPagesRaw) as Record<string, number>,
      openDocumentIds: (element.getAttribute("data-open-document-ids") ?? "")
        .split(",")
        .filter(Boolean),
      projectId: element.getAttribute("data-project-id") ?? "",
    };
  });
}

function documentCard(page: Page, title: string) {
  return page
    .getByText(title, { exact: true })
    .locator(
      "xpath=ancestor::div[.//button[normalize-space(.)='Open' or normalize-space(.)='Active' or normalize-space(.)='Activate']][1]",
    );
}

async function openProjectsView(page: Page) {
  await page.getByRole("button", { name: "Projects" }).click();
  await expect(
    page.getByRole("heading", { name: "Documents", exact: true }),
  ).toBeVisible();
}

async function openDocumentFromProjects(page: Page, title: string) {
  const card = documentCard(page, title);
  await expect(card.getByRole("button", { name: "Open" })).toBeEnabled({
    timeout: 15000,
  });
  await card.getByRole("button", { name: "Open" }).click();
  await expect(card.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
}

async function setDocumentPage(
  page: Page,
  documentId: string,
  pageNumber: number,
) {
  await page.waitForFunction(
    () => typeof window.__mathReaderSetDocumentPage === "function",
  );
  await page.evaluate(
    ({ targetDocumentId, targetPageNumber }) => {
      window.__mathReaderSetDocumentPage?.(targetDocumentId, targetPageNumber);
    },
    { targetDocumentId: documentId, targetPageNumber: pageNumber },
  );
}

async function reportDocumentPage(
  page: Page,
  documentId: string,
  pageNumber: number,
) {
  await page.waitForFunction(
    () => typeof window.__mathReaderReportDocumentPage === "function",
  );
  await page.evaluate(
    ({ targetDocumentId, targetPageNumber }) => {
      window.__mathReaderReportDocumentPage?.(
        targetDocumentId,
        targetPageNumber,
      );
    },
    { targetDocumentId: documentId, targetPageNumber: pageNumber },
  );
}

async function expectRestoredProjectAWorkspace(page: Page) {
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
}

test("root load restores persisted workspace instead of the first API project", async ({
  page,
}) => {
  await setupMockApi(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto("/");
  await openProjectsView(page);

  await expect(
    page.getByRole("button", {
      name: "Rename project Alpha Persisted Project",
    }),
  ).toBeVisible();
  await expect(
    page.getByText("Alpha First Paper", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Alpha Second Paper", { exact: true }),
  ).toBeVisible();

  await expectRestoredProjectAWorkspace(page);
  await expect
    .poll(() =>
      readWorkspaceState(page).then(
        (state) => state?.projects[PROJECT_ALPHA_ID],
      ),
    )
    .toMatchObject({
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
});

test("user-created workspace snapshot persists and restores on root navigation", async ({
  page,
}) => {
  await setupMockApi(page);

  await page.goto("/");
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect(
    page.getByRole("button", {
      name: "Rename project Alpha Persisted Project",
    }),
  ).toBeVisible();

  await openDocumentFromProjects(page, "Alpha First Paper");
  await openDocumentFromProjects(page, "Alpha Second Paper");
  await setDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);

  await expect
    .poll(() => readWorkspaceState(page), { timeout: 20000 })
    .toMatchObject({
      activeProjectId: PROJECT_ALPHA_ID,
      projects: {
        [PROJECT_ALPHA_ID]: {
          openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
          activeDocumentId: DOC_ALPHA_SECOND_ID,
          pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 2 },
        },
      },
    });

  await page.goto("/");
  await openProjectsView(page);
  await expectRestoredProjectAWorkspace(page);

  await page.waitForTimeout(1100);
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 1);
  await expect
    .poll(() => readProbeState(page), { timeout: 10000 })
    .toMatchObject({
      currentPages: { [DOC_ALPHA_FIRST_ID]: 1 },
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then(
        (state) => state?.projects[PROJECT_ALPHA_ID]?.pageByDocumentId,
      ),
    )
    .toMatchObject({ [DOC_ALPHA_FIRST_ID]: 1 });
});

test("explicit URL project and document query parameters override persistence", async ({
  page,
}) => {
  await setupMockApi(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto(`/?projectId=${PROJECT_BETA_ID}`);
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });

  await writeWorkspaceState(page, persistedProjectAWorkspace());
  await page.goto(
    `/?projectId=${PROJECT_BETA_ID}&documentIds=${encodeURIComponent(
      DOC_BETA_ONLY_ID,
    )}`,
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_BETA_ID,
      openDocumentIds: [DOC_BETA_ONLY_ID],
      activeDocumentId: DOC_BETA_ONLY_ID,
    });
});

test("stale persisted project and document IDs are ignored without error toasts", async ({
  page,
}) => {
  await setupMockApi(page);
  await seedWorkspaceState(page, {
    activeProjectId: PROJECT_MISSING_ID,
    projects: {
      [PROJECT_MISSING_ID]: {
        openDocumentIds: [DOC_MISSING_ID],
        activeDocumentId: DOC_MISSING_ID,
        pageByDocumentId: { [DOC_MISSING_ID]: 3 },
        updatedAt: now,
      },
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [
          DOC_ALPHA_FIRST_ID,
          DOC_MISSING_ID,
          DOC_ALPHA_SECOND_ID,
        ],
        activeDocumentId: DOC_MISSING_ID,
        pageByDocumentId: {
          [DOC_ALPHA_FIRST_ID]: 2,
          [DOC_MISSING_ID]: 5,
        },
        updatedAt: now,
      },
    },
  });

  await page.goto("/");
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });
  await expect(
    page.getByText(/Failed to open PDF|Failed to load PDF|Could not/),
  ).toHaveCount(0);
  await expect
    .poll(() => readWorkspaceState(page))
    .toMatchObject({
      activeProjectId: PROJECT_BETA_ID,
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then((state) =>
        Boolean(state?.projects[PROJECT_MISSING_ID]),
      ),
    )
    .toBe(false);

  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then(
        (state) => state?.projects[PROJECT_ALPHA_ID],
      ),
    )
    .toMatchObject({
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then((state) =>
        Object.keys(state?.projects[PROJECT_ALPHA_ID]?.pageByDocumentId ?? {}),
      ),
    )
    .not.toContain(DOC_MISSING_ID);
});

test("local-only and invalid document IDs are not restored or fetched as PDFs", async ({
  page,
}) => {
  const log = await setupMockApi(page);
  await seedWorkspaceState(page, {
    activeProjectId: PROJECT_ALPHA_ID,
    projects: {
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [LOCAL_ONLY_DOCUMENT_ID, DOC_ALPHA_FIRST_ID],
        activeDocumentId: LOCAL_ONLY_DOCUMENT_ID,
        pageByDocumentId: {
          [LOCAL_ONLY_DOCUMENT_ID]: 9,
          [DOC_ALPHA_FIRST_ID]: 2,
        },
        updatedAt: now,
      },
    },
  });

  await page.goto("/");
  await openProjectsView(page);

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then(
        (state) => state?.projects[PROJECT_ALPHA_ID],
      ),
    )
    .toMatchObject({
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  await expect
    .poll(() =>
      readWorkspaceState(page).then((state) =>
        Object.keys(state?.projects[PROJECT_ALPHA_ID]?.pageByDocumentId ?? {}),
      ),
    )
    .not.toContain(LOCAL_ONLY_DOCUMENT_ID);
  expect(log.documentPdfRequests).not.toContain(LOCAL_ONLY_DOCUMENT_ID);
});
