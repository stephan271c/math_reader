import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { OcrSettingsStatus } from "@/lib/api/ocr-settings";
import { queryKeys } from "@/lib/query-keys";
import { OcrSettingsPanel } from "./ocr-settings-panel";

const apiUrl = "http://ocr-panel.test";

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function renderPanel(client = createQueryClient(), panelApiUrl = apiUrl) {
  return {
    client,
    view: render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(OcrSettingsPanel, {
          apiUrl: panelApiUrl,
          key: panelApiUrl,
        }),
      ),
    ),
  };
}

function glmStatus(): OcrSettingsStatus {
  return {
    active: { provider: "glmocr" },
    configured: { provider: "glmocr" },
    restart_required: false,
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
  assert.equal(view.getByRole("status").textContent, "Loading OCR settings…");

  pendingGet.resolve(Response.json(glmStatus()));
  await view.findByRole("radio", { name: /^GLM-OCR/ });
});

test("GET failures are visible in the OCR page", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json(
      {
        error: {
          code: "ocr_configuration_error",
          message: "Could not load the OCR configuration.",
          request_id: "request-load",
        },
      },
      { status: 500 },
    );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { view } = renderPanel();

  assert.equal(
    (await view.findByRole("alert")).textContent,
    "Could not load the OCR configuration.",
  );
});

test("save is enabled only while OCR settings differ from the configured value", async (t) => {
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

  const user = userEvent.setup();
  const { view } = renderPanel();
  const glmRadio = await view.findByRole("radio", { name: /^GLM-OCR/ });
  const saveButton = view.getByRole("button", { name: "Save OCR settings" });
  assert.equal((saveButton as HTMLButtonElement).disabled, true);

  await user.click(view.getByRole("radio", { name: /^MinerU/ }));
  assert.equal((saveButton as HTMLButtonElement).disabled, false);

  await user.click(glmRadio);
  assert.equal((saveButton as HTMLButtonElement).disabled, true);

  await user.click(view.getByRole("radio", { name: /^MinerU/ }));
  await user.click(saveButton);
  await view.findByText(/Please restart the app/);

  assert.equal(putCount, 1);
  assert.equal((saveButton as HTMLButtonElement).disabled, true);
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
    (await view.findByRole("alert")).textContent,
    "Enter an absolute MinerU executable path.",
  );
  assert.equal(putCount, 0);
});

test("OCR settings come from the API and saves preserve typed payloads", async (t) => {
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
  assert.ok(view.getByText("/opt/mineru/.venv/bin/mineru"));
  const pathInput = view.getByLabelText("Executable path") as HTMLInputElement;
  const posixPath = "/opt/MinerU env/bin/mineru";
  await user.type(pathInput, posixPath);
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  await view.findByText(/Please restart the app/);
  assert.deepEqual(putBodies, [
    { provider: "mineru", mineru_executable: posixPath },
  ]);
  assert.equal(
    view.getByRole("status").textContent,
    "Please restart the app for this change to take effect.",
  );
  assert.equal(
    view.queryByText(
      /OCR worker checks the selected executable when Math Reader starts/i,
    ),
    null,
  );

  await user.click(view.getByRole("radio", { name: /^GLM-OCR/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));
  await waitFor(() => {
    assert.equal(view.queryByText(/Please restart the app/), null);
  });
  assert.deepEqual(putBodies.at(-1), { provider: "glmocr" });
});

test("active MinerU shows executable guidance without an API status card", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json({
      active: {
        provider: "mineru",
        mineru_executable: "/opt/MinerU env/bin/mineru",
      },
      configured: {
        provider: "mineru",
        mineru_executable: "/opt/MinerU env/bin/mineru",
      },
      restart_required: false,
    } satisfies OcrSettingsStatus);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const { view } = renderPanel();

  await view.findByDisplayValue("/opt/MinerU env/bin/mineru");
  assert.equal(
    view.queryByText(
      /OCR worker checks the selected executable when Math Reader starts/i,
    ),
    null,
  );
  assert.equal(view.queryByText("Active MinerU status"), null);
  assert.equal(view.queryByText("Availability:"), null);
  assert.equal(view.queryByText(/Version:/), null);
});

test("active MinerU and failed PUT stay visible without selecting GLM", async (t) => {
  const mineruStatus: OcrSettingsStatus = {
    active: {
      provider: "mineru",
      mineru_executable: "/opt/mineru/bin/mineru",
    },
    configured: {
      provider: "mineru",
      mineru_executable: "/opt/mineru/bin/mineru",
    },
    restart_required: false,
  };
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(mineruStatus);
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
  await view.findByDisplayValue("/opt/mineru/bin/mineru");
  assert.equal(
    (view.getByRole("radio", { name: /^MinerU/ }) as HTMLInputElement).checked,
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

test("duplicate save clicks start one mutation", async (t) => {
  let putCount = 0;
  const pendingPut = deferredResponse();
  t.after(() => pendingPut.resolve(Response.json(glmStatus())));
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(glmStatus());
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
  const saveButton = view.getByRole("button", { name: "Save OCR settings" });

  await user.dblClick(saveButton);

  await waitFor(() => assert.equal(putCount, 1));
  assert.equal((saveButton as HTMLButtonElement).disabled, true);
  pendingPut.resolve(
    Response.json({
      ...glmStatus(),
      configured: { provider: "mineru", mineru_executable: null },
      restart_required: true,
    }),
  );
  await view.findByText(/Please restart the app/);
});

test("edits made while a save is pending survive its response", async (t) => {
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
  const savingButton = view.getByRole("button", { name: "Saving…" });

  assert.equal((savingButton as HTMLButtonElement).disabled, true);
  savingButton.click();
  assert.equal(putCount, 1);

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
});

test("query cache refreshes a pristine draft but preserves newer edits", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => Response.json(glmStatus());
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = createQueryClient();
  const user = userEvent.setup();
  const { view } = renderPanel(client);
  await view.findByRole("radio", { name: /^GLM-OCR/ });

  act(() => {
    client.setQueryData(queryKeys.ocrSettings(apiUrl), {
      ...glmStatus(),
      configured: {
        provider: "mineru",
        mineru_executable: "/canonical/mineru",
      },
      restart_required: true,
    } satisfies OcrSettingsStatus);
  });
  const input = await view.findByLabelText("Executable path");
  assert.equal((input as HTMLInputElement).value, "/canonical/mineru");

  await user.clear(input);
  await user.type(input, "/newer/user/input");
  act(() => {
    client.setQueryData(queryKeys.ocrSettings(apiUrl), {
      ...glmStatus(),
      configured: {
        provider: "mineru",
        mineru_executable: "/stale/cache/path",
      },
      restart_required: true,
    } satisfies OcrSettingsStatus);
  });

  assert.equal((input as HTMLInputElement).value, "/newer/user/input");
});

test("reopening refreshes a pristine draft from the canonical GET", async (t) => {
  let status = glmStatus();
  let getCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    getCount += 1;
    return Response.json(status);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = createQueryClient();
  const first = renderPanel(client);
  await first.view.findByRole("radio", { name: /^GLM-OCR/ });
  first.view.unmount();

  status = {
    ...status,
    configured: {
      provider: "mineru",
      mineru_executable: "/canonical/after-reopen/mineru",
    },
    restart_required: true,
  };
  const reopened = renderPanel(client);

  const input = await reopened.view.findByLabelText("Executable path");
  assert.equal(
    (input as HTMLInputElement).value,
    "/canonical/after-reopen/mineru",
  );
  assert.equal(getCount, 2);
});

test("an obsolete response updates only its original API URL query", async (t) => {
  const backendAUrl = "http://ocr-panel-a.test";
  const backendBUrl = "http://ocr-panel-b.test";
  const pendingBackendAPut = deferredResponse();
  t.after(() => pendingBackendAPut.resolve(Response.json(glmStatus())));
  const backendAStatus: OcrSettingsStatus = {
    ...glmStatus(),
    configured: { provider: "mineru", mineru_executable: null },
    restart_required: true,
  };
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "GET") {
      return Response.json(glmStatus());
    }
    if (new URL(request.url).origin === backendAUrl) {
      return pendingBackendAPut.promise;
    }
    return Response.json(glmStatus());
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const client = createQueryClient();
  const user = userEvent.setup();
  const view = render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(OcrSettingsPanel, {
        apiUrl: backendAUrl,
        key: backendAUrl,
      }),
    ),
  );
  await user.click(await view.findByRole("radio", { name: /^MinerU/ }));
  await user.click(view.getByRole("button", { name: "Save OCR settings" }));

  view.rerender(
    createElement(
      QueryClientProvider,
      { client },
      createElement(OcrSettingsPanel, {
        apiUrl: backendBUrl,
        key: backendBUrl,
      }),
    ),
  );
  const backendBRadio = await view.findByRole("radio", { name: /^GLM-OCR/ });
  pendingBackendAPut.resolve(Response.json(backendAStatus));

  await waitFor(() => {
    assert.deepEqual(
      client.getQueryData(queryKeys.ocrSettings(backendAUrl)),
      backendAStatus,
    );
  });
  assert.deepEqual(
    client.getQueryData(queryKeys.ocrSettings(backendBUrl)),
    glmStatus(),
  );
  assert.equal((backendBRadio as HTMLInputElement).checked, true);
  assert.equal(view.queryByText(/Please restart the app/), null);
});
