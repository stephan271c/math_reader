import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  createManualLlmModel,
  getLlmProviderConnection,
  listLlmModels,
  putLlmProviderConnection,
  refreshLlmModels,
  updateManualLlmModel,
} from "@/lib/api/llm-registry";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";

test("generated public API types contain no credential route fields", async () => {
  const generatedTypes = await readFile(
    new URL("../api-client/types.gen.ts", import.meta.url),
    "utf8",
  );
  assert.doesNotMatch(generatedTypes, /credential(?:Id|_id|Label|_label)/);
});

test("registry requests use singular connections and provider/model route identity", async () => {
  const requests: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      requests.push(request);
      if (request.url.endsWith("/connection")) {
        return jsonResponse({
          authentication_kind: "api_key",
          base_url_override: null,
          configured: true,
          enabled: true,
          provider_id: "provider-a",
        });
      }
      if (request.method === "PATCH") {
        return jsonResponse({
          available: true,
          capability_hints: {},
          reasoning_control: null,
          context_limit: null,
          discovered_at: null,
          discovery_source: "manual",
          display_name: "Renamed model",
          enabled: true,
          id: "model-a",
          output_limit: null,
          provider_id: "provider-a",
          remote_model_id: "local/model-a",
        });
      }
      if (request.method === "POST" && request.url.endsWith("/models")) {
        return jsonResponse({
          available: true,
          capability_hints: {},
          reasoning_control: null,
          context_limit: null,
          discovered_at: null,
          discovery_source: "manual",
          display_name: "Model A",
          enabled: true,
          id: "model-a",
          output_limit: null,
          provider_id: "provider-a",
          remote_model_id: "local/model-a",
        });
      }
      return jsonResponse({ provider_id: "provider-a", models: [] });
    },
    async () => {
      const status = await putLlmProviderConnection(
        "http://api.test",
        "provider-a",
        {
          authentication_kind: "api_key",
          secret_json: { api_key: "write-only" },
        },
      );
      assert.equal(status.configured, true);
      assert.equal("secret_json" in status, false);
      await getLlmProviderConnection("http://api.test", "provider-a");
      await listLlmModels("http://api.test", "provider-a");
      await refreshLlmModels("http://api.test", "provider-a");
      await createManualLlmModel("http://api.test", "provider-a", {
        remote_model_id: "local/model-a",
        display_name: "Model A",
      });
      await updateManualLlmModel("http://api.test", "provider-a", "model-a", {
        display_name: "Renamed model",
      });
    },
  );

  assert.deepEqual(
    requests.map(({ method, url }) => [method, url]),
    [
      ["PUT", "http://api.test/api/v1/llm/providers/provider-a/connection"],
      ["GET", "http://api.test/api/v1/llm/providers/provider-a/connection"],
      ["GET", "http://api.test/api/v1/llm/providers/provider-a/models"],
      [
        "POST",
        "http://api.test/api/v1/llm/providers/provider-a/models/refresh",
      ],
      ["POST", "http://api.test/api/v1/llm/providers/provider-a/models"],
      [
        "PATCH",
        "http://api.test/api/v1/llm/providers/provider-a/models/model-a",
      ],
    ],
  );
  assert.deepEqual(requests[0].jsonBody, {
    authentication_kind: "api_key",
    secret_json: { api_key: "write-only" },
  });
  assert.equal(requests[1].bodyText, "");
  assert.equal(requests[2].bodyText, "");
  assert.equal(requests[3].bodyText, "");
  assert.deepEqual(requests[4].jsonBody, {
    remote_model_id: "local/model-a",
    display_name: "Model A",
  });
  assert.deepEqual(requests[5].jsonBody, { display_name: "Renamed model" });
});
