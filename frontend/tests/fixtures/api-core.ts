import type { Page, Request, Route } from "@playwright/test";

import {
  allowBrowserOrigin,
  reportBrowserContractViolation,
} from "./browser-contract";

export const API_ORIGIN = "http://localhost:8000";

export const corsHeaders = {
  "access-control-allow-headers": "content-type",
  "access-control-allow-methods": "GET,POST,PUT,PATCH,DELETE,OPTIONS",
  "access-control-allow-origin": "*",
  "access-control-expose-headers": "x-resumable-stream-id",
};

export type MockApiContext = {
  method: string;
  path: string;
  request: Request;
  route: Route;
  url: URL;
};

export type MockApiHandler = (context: MockApiContext) => Promise<boolean>;

export async function installMockApi(
  page: Page,
  handlers: MockApiHandler[],
  unhandledDetail = (context: MockApiContext) =>
    `Unhandled test route: ${context.method} ${context.path}`,
  apiOrigin = API_ORIGIN,
) {
  allowBrowserOrigin(page, apiOrigin);
  await page.route(`${apiOrigin}/api/v1/**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const context: MockApiContext = {
      method: request.method(),
      path: url.pathname,
      request,
      route,
      url,
    };

    if (context.method === "OPTIONS") {
      await fulfillNoContent(route);
      return;
    }

    for (const handler of handlers) {
      if (await handler(context)) {
        return;
      }
    }

    const detail = unhandledDetail(context);
    reportBrowserContractViolation(page, detail);
    await fulfillJson(
      route,
      errorResponse("unhandled_mock_route", detail),
      500,
    );
  });
}

export async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    body: JSON.stringify(body),
    headers: {
      ...corsHeaders,
      "content-type": "application/json",
    },
    status,
  });
}

export async function fulfillNoContent(route: Route) {
  await route.fulfill({
    body: "",
    headers: corsHeaders,
    status: 204,
  });
}

export function errorResponse(
  code: string,
  message: string,
  details: Record<string, unknown> = {},
) {
  return {
    error: {
      code,
      details,
      message,
      request_id: "playwright-mock-request",
    },
  };
}
