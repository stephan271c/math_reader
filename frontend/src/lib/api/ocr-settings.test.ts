import test from "node:test";
import assert from "node:assert/strict";

import { getOcrSettings, updateOcrSettings } from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";

const apiUrl = "http://ocr-settings.test";

test("getOcrSettings uses the typed route and forwards cancellation", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];
  globalThis.fetch = async (input, init) => {
    requests.push(input instanceof Request ? input : new Request(input, init));
    return Response.json({
      active: { provider: "glmocr" },
      configured: { provider: "glmocr" },
      restart_required: false,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const controller = new AbortController();
  const status = await responseData(
    getOcrSettings({
      client: backendClient(apiUrl),
      signal: controller.signal,
    }),
  );
  const request = requests[0];
  assert.ok(request);

  assert.equal(request.url, apiUrl + "/api/v1/settings/ocr");
  assert.equal(request.method, "GET");
  assert.equal(request.signal.aborted, false);
  controller.abort();
  assert.equal(request.signal.aborted, true);
  assert.equal(status.configured.provider, "glmocr");
});

test("updateOcrSettings preserves an explicit POSIX path exactly", async (t) => {
  const originalFetch = globalThis.fetch;
  const bodies: unknown[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    bodies.push(await request.json());
    const configured = bodies.at(-1);
    return Response.json({
      active: { provider: "glmocr" },
      configured,
      restart_required: true,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const posixPath = "/opt/MinerU env/bin/mineru";
  await updateOcrSettings({
    body: {
      provider: "mineru",
      mineru_executable: posixPath,
    },
    client: backendClient(apiUrl),
  });

  assert.deepEqual(bodies, [
    { provider: "mineru", mineru_executable: posixPath },
  ]);
});

test("configured client exposes backend OCR error messages", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json(
      {
        error: {
          code: "ocr_configuration_error",
          message: "OCR configuration could not be written.",
          request_id: "request-ocr",
        },
      },
      { status: 500 },
    );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  await assert.rejects(
    () =>
      updateOcrSettings({
        body: { provider: "glmocr" },
        client: backendClient(apiUrl),
      }),
    /OCR configuration could not be written/,
  );
});
