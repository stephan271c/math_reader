import { once } from "node:events";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import type { Request as PlaywrightRequest } from "@playwright/test";

import { expect, test, type Page } from "./fixtures/test";

import { installMockApi } from "./fixtures/api-core";
import { expectBrowserContractViolation } from "./fixtures/browser-contract";
import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";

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

async function fetchOutcome(pageUrl: string, page: Page) {
  return page.evaluate(async (url) => {
    try {
      const response = await fetch(url);
      return { status: response.status, type: "response" } as const;
    } catch {
      return { type: "rejected" } as const;
    }
  }, pageUrl);
}

test.describe("browser request contract", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          message: "Failed to load resource",
          urlPath: "/api/v1/unregistered-fixture-route",
        },
      ],
    },
  });

  test("an unknown mocked API path aborts before reaching the controlled server", async ({
    page,
  }) => {
    const probe = await startContactProbe();
    try {
      const path = "/api/v1/unregistered-fixture-route";
      expectBrowserContractViolation(page, `Unhandled test route: GET ${path}`);
      await installMockApi(page, [], undefined, probe.origin);

      await expect(
        fetchOutcome(`${probe.origin}${path}`, page),
      ).resolves.toEqual({ type: "rejected" });
      expect(probe.contactCount()).toBe(0);
    } finally {
      await probe.close();
    }
  });
});

test.describe("external request contract", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          message: "Failed to load resource",
          urlPath: "/outside-browser-contract",
        },
      ],
    },
  });

  test("a forbidden external request aborts before reaching a real server", async ({
    page,
  }) => {
    const probe = await startContactProbe();
    try {
      const url = `${probe.origin}/outside-browser-contract`;
      expectBrowserContractViolation(
        page,
        `forbidden external request: GET ${url}`,
      );

      await expect(fetchOutcome(url, page)).resolves.toEqual({
        type: "rejected",
      });
      expect(probe.contactCount()).toBe(0);
    } finally {
      await probe.close();
    }
  });
});

test("a legacy apiUrl is canonicalized away without contacting its origin", async ({
  page,
}) => {
  const probe = await startContactProbe();
  const suppliedOriginRequests: string[] = [];
  const recordSuppliedOriginRequest = (request: PlaywrightRequest) => {
    if (new URL(request.url()).origin === probe.origin) {
      suppliedOriginRequests.push(request.url());
    }
  };
  page.on("request", recordSuppliedOriginRequest);
  try {
    await setupSidebarWorkflowMocks(page);
    const legacyApiUrl = `${probe.origin}/navigation-controlled-backend`;

    await page.goto(
      `/?projectId=${PROJECT_ALPHA_ID}&apiUrl=${encodeURIComponent(legacyApiUrl)}`,
    );

    await expect
      .poll(() => new URL(page.url()).searchParams.has("apiUrl"))
      .toBe(false);
    expect(new URL(page.url()).searchParams.get("projectId")).toBe(
      PROJECT_ALPHA_ID,
    );
    expect(suppliedOriginRequests).toEqual([]);
    expect(probe.contactCount()).toBe(0);
  } finally {
    page.off("request", recordSuppliedOriginRequest);
    await probe.close();
  }
});
