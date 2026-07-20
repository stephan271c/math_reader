import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { OcrSettingsStatus } from "@/lib/api/ocr-settings";
import { OcrSettingsPanel } from "./ocr-settings-panel";

const apiUrl = "http://ocr-panel.test";

function queryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function renderPanel(client = queryClient()) {
  return {
    client,
    view: render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(OcrSettingsPanel, { apiUrl }),
      ),
    ),
  };
}

function glmStatus(): OcrSettingsStatus {
  return {
    active: { provider: "glmocr" },
    configured: { provider: "glmocr" },
    restart_required: false,
    active_mineru_runtime: null,
  };
}

function deferredResponse(): {
  promise: Promise<Response>;
  resolve: (response: Response) => void;
} {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

test("loading OCR settings is visible until the initial request resolves", async (t) => {
  const pendingGet = deferredResponse();
  t.after(() => pendingGet.resolve(Response.json(glmStatus())));
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => pendingGet.promise;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { view } = renderPanel();
  assert.equal(
    view.getByRole("status").textContent,
    "Loading OCR settings…",
  );

  pendingGet.resolve(Response.json(glmStatus()));
  await view.findByRole("radio", { name: /^GLM-OCR/ });
});

test("an explicit MinerU path cannot be blank", async (t) => {
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(glmStatus());
    }
    putCount += 1;
    return Response.json(glmStatus());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("radio", { name: "Use an executable path" }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  assert.equal(
    view.getByRole("alert").textContent,
    "Enter an absolute MinerU executable path.",
  );
  assert.equal(putCount, 0);
});

test("OCR settings come from the API and explicit saves preserve native paths", async (t) => {
  window.localStorage.setItem(
    "lg:chat:settings",
    JSON.stringify({
      state: { ocrProvider: "mineru", mineruExecutable: "/wrong/local/path" },
      version: 3,
    }),
  );
  t.after(() => window.localStorage.clear());

  let status = glmStatus();
  const putBodies: unknown[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(status);
    }
    if (request.method === "PUT") {
      const configured = (await request.json()) as
        | { provider: "glmocr" }
        | { provider: "mineru"; mineru_executable: string | null };
      putBodies.push(configured);
      status = {
        ...status,
        configured,
        restart_required:
          configured.provider !== status.active.provider ||
          JSON.stringify(configured) !== JSON.stringify(status.active),
      };
      return Response.json(status);
    }
    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  const glmRadio = await view.findByRole("radio", { name: /^GLM-OCR/ });
  assert.equal((glmRadio as HTMLInputElement).checked, true);

  await user.click(view.getByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("radio", { name: "Use an executable path" }));
  const pathInput = view.getByLabelText("Executable path") as HTMLInputElement;
  const windowsPath = "C:\\Program Files\\MinerU\\.venv\\Scripts\\mineru.exe";
  await user.type(pathInput, windowsPath);
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  await view.findByText(/Please restart the app/);
  assert.deepEqual(putBodies, [
    { provider: "mineru", mineru_executable: windowsPath },
  ]);
  assert.match(
    view.getByRole("status").textContent ?? "",
    /continue using GLM-OCR/,
  );
  assert.ok(view.getByText(/availability has not been checked yet/i));

  await user.click(view.getByRole("radio", { name: /^GLM-OCR/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await waitFor(() => {
    assert.equal(view.queryByText(/Please restart the app/), null);
  });
  assert.deepEqual(putBodies.at(-1), { provider: "glmocr" });
});

test("unavailable MinerU and mutation failures stay visible without selecting GLM", async (t) => {
  const unavailableStatus: OcrSettingsStatus = {
    active: {
      provider: "mineru",
      mineru_executable: "/opt/mineru/bin/mineru",
    },
    configured: {
      provider: "mineru",
      mineru_executable: "/opt/mineru/bin/mineru",
    },
    restart_required: false,
    active_mineru_runtime: {
      available: false,
      executable: "/opt/mineru/bin/mineru",
      version: null,
      discovery_source: "configured",
      reason: "MinerU failed its startup version check.",
    },
  };
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(unavailableStatus);
    }
    return Response.json(
      {
        error: {
          code: "ocr_configuration_error",
          message: "Could not write OCR configuration.",
          request_id: "request-write",
        },
      },
      { status: 500 },
    );
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  await view.findByText("MinerU failed its startup version check.");
  assert.equal(
    (
      view.getByRole("radio", {
        name: /^MinerU/,
      }) as HTMLInputElement
    ).checked,
    true,
  );

  await user.click(view.getByRole("radio", { name: /^GLM-OCR/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await view.findByText("Could not write OCR configuration.");
  assert.equal(
    (view.getByRole("radio", { name: /^GLM-OCR/ }) as HTMLInputElement).checked,
    true,
  );
  assert.equal(view.queryByText(/Please restart the app/), null);
});

test("cache publication failure cannot reclassify or repeat a successful PUT", async (t) => {
  let status = glmStatus();
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(status);
    }
    putCount += 1;
    status = {
      ...status,
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: true,
    };
    return Response.json(status);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = queryClient();
  const user = userEvent.setup();
  const { view } = renderPanel(client);
  await view.findByRole("radio", { name: /^GLM-OCR/ });
  t.mock.method(client, "setQueryData", () => {
    throw new Error("cache publication failed");
  });

  await user.click(view.getByRole("radio", { name: /^MinerU/ }));
  const saveButton = view.getByRole("button", { name: "Save OCR settings" });
  fireEvent.click(saveButton);
  fireEvent.click(saveButton);

  await view.findByText(/local settings cache could not be updated/);
  assert.equal(putCount, 1);
  assert.ok(view.getByText(/Please restart the app/));
  assert.equal(view.queryByText(/Failed to save OCR settings/), null);
});

test("edits made while a save is pending survive its successful response", async (t) => {
  let status = glmStatus();
  let putCount = 0;
  const pendingPut = deferredResponse();
  t.after(() => pendingPut.resolve(Response.json(status)));
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(status);
    }
    putCount += 1;
    return pendingPut.promise;
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await user.click(view.getByRole("radio", { name: "Use an executable path" }));
  const pathInput = view.getByLabelText("Executable path") as HTMLInputElement;
  await user.type(pathInput, "/newer/mineru");

  status = {
    ...status,
    configured: { provider: "mineru", mineru_executable: null },
    restart_required: true,
  };
  pendingPut.resolve(Response.json(status));

  await view.findByText(/Please restart the app/);
  assert.equal(pathInput.value, "/newer/mineru");
  assert.equal(
    (
      view.getByRole("radio", {
        name: "Use an executable path",
      }) as HTMLInputElement
    ).checked,
    true,
  );
  assert.equal(putCount, 1);
});

test("a pending PUT cannot publish backend A state into backend B", async (t) => {
  const backendAUrl = "http://ocr-panel-a.test";
  const backendBUrl = "http://ocr-panel-b.test";
  const pendingBackendAPut = deferredResponse();
  t.after(() => pendingBackendAPut.resolve(Response.json(glmStatus())));
  const backendAStatus: OcrSettingsStatus = {
    ...glmStatus(),
    configured: { provider: "mineru", mineru_executable: null },
    restart_required: true,
  };
  const backendBPutBodies: unknown[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const requestUrl = new URL(request.url);
    if (request.method === "GET") {
      return Response.json(glmStatus());
    }
    if (requestUrl.origin === backendAUrl) {
      return pendingBackendAPut.promise;
    }
    const body = await request.json();
    backendBPutBodies.push(body);
    return Response.json(glmStatus());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = queryClient();
  const user = userEvent.setup();
  const view = render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(OcrSettingsPanel, { apiUrl: backendAUrl }),
    ),
  );
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  view.rerender(
    createElement(
      QueryClientProvider,
      { client },
      createElement(OcrSettingsPanel, { apiUrl: backendBUrl }),
    ),
  );
  const backendBRadio = await view.findByRole("radio", { name: /^GLM-OCR/ });
  pendingBackendAPut.resolve(Response.json(backendAStatus));
  await waitFor(() => {
    assert.equal(
      (view.getByRole("button", {
        name: "Save OCR settings",
      }) as HTMLButtonElement).disabled,
      false,
    );
  });

  assert.equal((backendBRadio as HTMLInputElement).checked, true);
  assert.equal(view.queryByText(/Please restart the app/), null);
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await waitFor(() => assert.equal(backendBPutBodies.length, 1));
  assert.deepEqual(backendBPutBodies, [{ provider: "glmocr" }]);
});

test("a failed refresh preserves the authoritative saved status", async (t) => {
  let status = glmStatus();
  let getCount = 0;
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      getCount += 1;
      if (getCount === 1) {
        return Response.json(status);
      }
      return Response.json(
        {
          error: {
            code: "ocr_status_error",
            message: "Could not refresh OCR settings.",
            request_id: "request-refresh",
          },
        },
        { status: 500 },
      );
    }
    putCount += 1;
    status = {
      ...status,
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: true,
    };
    return Response.json(status);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  await view.findByText(/latest status could not be refreshed/);
  assert.equal(
    (view.getByRole("radio", { name: /^MinerU/ }) as HTMLInputElement).checked,
    true,
  );
  assert.ok(view.getByText(/Please restart the app/));
  assert.equal(view.queryByText("Could not refresh OCR settings."), null);
  assert.equal(putCount, 1);
});

test("a delayed refresh from save one cannot publish after save two", async (t) => {
  const pendingFirstRefresh = deferredResponse();
  t.after(() => pendingFirstRefresh.resolve(Response.json(glmStatus())));
  const firstSavedStatus: OcrSettingsStatus = {
    ...glmStatus(),
    configured: { provider: "mineru", mineru_executable: null },
    restart_required: true,
  };
  let getCount = 0;
  let putCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      getCount += 1;
      if (getCount === 2) {
        return pendingFirstRefresh.promise;
      }
      return Response.json(glmStatus());
    }
    putCount += 1;
    return Response.json(putCount === 1 ? firstSavedStatus : glmStatus());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const user = userEvent.setup();
  const { view } = renderPanel();
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await view.findByText(/Please restart the app/);
  await waitFor(() => assert.equal(getCount, 2));

  await user.click(view.getByRole("radio", { name: /^GLM-OCR/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await waitFor(() => {
    assert.equal(view.queryByText(/Please restart the app/), null);
    assert.equal(getCount, 3);
  });

  await act(async () => {
    pendingFirstRefresh.resolve(
      Response.json(
        {
          error: {
            code: "ocr_status_error",
            message: "Stale refresh failed.",
            request_id: "request-stale-refresh",
          },
        },
        { status: 500 },
      ),
    );
    await pendingFirstRefresh.promise;
  });

  assert.equal(view.queryByText(/latest status could not be refreshed/), null);
  assert.equal(
    (view.getByRole("radio", { name: /^GLM-OCR/ }) as HTMLInputElement).checked,
    true,
  );
  assert.equal(view.queryByText(/Please restart the app/), null);
  assert.equal(putCount, 2);
});

test("query-cache updates and an obsolete open request cannot replace newer input", async (t) => {
  const firstResponse = deferredResponse();
  t.after(() => firstResponse.resolve(Response.json(glmStatus())));
  let getCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method !== "GET") {
      return new Response("Unexpected request", { status: 500 });
    }
    getCount += 1;
    if (getCount === 1) {
      return firstResponse.promise;
    }
    return Response.json(glmStatus());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = queryClient();
  const first = renderPanel(client);
  await waitFor(() => assert.equal(getCount, 1));
  first.view.unmount();
  const second = renderPanel(client);
  const glmRadio = await second.view.findByRole("radio", {
    name: /^GLM-OCR/,
  });
  firstResponse.resolve(
    Response.json({
      active: { provider: "mineru", mineru_executable: null },
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: false,
      active_mineru_runtime: {
        available: true,
        executable: "/usr/bin/mineru",
        version: "2.5.0",
        discovery_source: "path",
        reason: null,
      },
    }),
  );
  await Promise.resolve();
  assert.equal((glmRadio as HTMLInputElement).checked, true);

  const user = userEvent.setup();
  await user.click(second.view.getByRole("radio", { name: /^MinerU/ }));
  await user.click(
    second.view.getByRole("radio", { name: "Use an executable path" }),
  );
  const input = second.view.getByLabelText(
    "Executable path",
  ) as HTMLInputElement;
  await user.type(input, "/newer/user/input");
  client.setQueryData(["backend", apiUrl, "settings", "ocr"], {
    active: { provider: "glmocr" },
    configured: { provider: "mineru", mineru_executable: "/stale/cache/path" },
    restart_required: true,
    active_mineru_runtime: null,
  });

  assert.equal(input.value, "/newer/user/input");
});
