import assert from "node:assert/strict";
import test from "node:test";

import {
  createLlmCredential,
  createManualLlmModel,
  listLlmModels,
  refreshLlmModels,
  updateManualLlmModel,
} from "@/lib/api/llm-registry";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";

test("registry requests keep provider and credential route identity explicit", async () => {
  const requests: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      requests.push(request);
      if (request.url.endsWith("/credentials")) {
        return jsonResponse({
          id: "credential-a",
          provider_id: "provider-a",
          label: "Primary",
          base_url_override: null,
          authentication_kind: "api_key",
          enabled: true,
          configured: true,
        });
      }
      return jsonResponse({
        provider_id: "provider-a",
        credential_id: "credential-a",
        models: [],
      });
    },
    async () => {
      const status = await createLlmCredential(
        "http://api.test",
        "provider-a",
        {
          label: "Primary",
          authentication_kind: "api_key",
          secret_json: { api_key: "write-only" },
        },
      );
      assert.equal(status.configured, true);
      assert.equal("secret_json" in status, false);
      await listLlmModels("http://api.test", "provider-a", "credential-a");
      await refreshLlmModels("http://api.test", "provider-a", "credential-a");
      await createManualLlmModel(
        "http://api.test",
        "provider-a",
        "credential-a",
        {
          remote_model_id: "local/model-a",
          display_name: "Model A",
        },
      );
      await updateManualLlmModel(
        "http://api.test",
        "provider-a",
        "credential-a",
        "model-a",
        { display_name: "Renamed model" },
      );
    },
  );

  assert.deepEqual(
    requests.map(({ method, url }) => [method, url]),
    [
      ["POST", "http://api.test/api/v1/llm/providers/provider-a/credentials"],
      [
        "GET",
        "http://api.test/api/v1/llm/providers/provider-a/credentials/credential-a/models",
      ],
      [
        "POST",
        "http://api.test/api/v1/llm/providers/provider-a/credentials/credential-a/models/refresh",
      ],
      [
        "POST",
        "http://api.test/api/v1/llm/providers/provider-a/credentials/credential-a/models",
      ],
      [
        "PATCH",
        "http://api.test/api/v1/llm/providers/provider-a/credentials/credential-a/models/model-a",
      ],
    ],
  );
  assert.deepEqual(requests[0].jsonBody, {
    label: "Primary",
    authentication_kind: "api_key",
    secret_json: { api_key: "write-only" },
  });
  assert.equal(requests[1].bodyText, "");
  assert.equal(requests[2].bodyText, "");
  assert.deepEqual(requests[3].jsonBody, {
    remote_model_id: "local/model-a",
    display_name: "Model A",
  });
  assert.deepEqual(requests[4].jsonBody, {
    display_name: "Renamed model",
  });
});
