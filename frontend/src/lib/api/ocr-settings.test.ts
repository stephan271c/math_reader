import test from "node:test";
import assert from "node:assert/strict";

import { getOcrSettings, updateOcrSettings } from "./ocr-settings";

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
      active_mineru_runtime: null,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const controller = new AbortController();
  const status = await getOcrSettings(apiUrl, { signal: controller.signal });
  const request = requests[0];
  assert.ok(request);

  assert.equal(request.url, apiUrl + "/api/v1/settings/ocr");
  assert.equal(request.method, "GET");
  assert.equal(request.signal.aborted, false);
  controller.abort();
  assert.equal(request.signal.aborted, true);
  assert.equal(status.configured.provider, "glmocr");
});

test("updateOcrSettings preserves explicit native paths exactly", async (t) => {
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
      active_mineru_runtime: null,
    });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const posixPath = "/opt/MinerU env/bin/mineru";
  const windowsPath = "C:\\Program Files\\MinerU\\.venv\\Scripts\\mineru.exe";
  await updateOcrSettings(apiUrl, {
    provider: "mineru",
    mineru_executable: posixPath,
  });
  await updateOcrSettings(apiUrl, {
    provider: "mineru",
    mineru_executable: windowsPath,
  });

  assert.deepEqual(bodies, [
    { provider: "mineru", mineru_executable: posixPath },
    { provider: "mineru", mineru_executable: windowsPath },
  ]);
});

test("OCR adapter exposes backend error messages", async (t) => {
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
    () => updateOcrSettings(apiUrl, { provider: "glmocr" }),
    /OCR configuration could not be written/,
  );
});
