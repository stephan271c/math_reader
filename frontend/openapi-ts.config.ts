import { defineConfig } from "@hey-api/openapi-ts";

export default defineConfig({
  input: ".openapi/backend.json",
  output: {
    clean: true,
    path: "src/lib/api-client",
    postProcess: [],
  },
  plugins: [
    // The fetch client runtime is intentionally bundled into the generated
    // client/core folders, so @hey-api/client-fetch is not a package dependency.
    {
      name: "@hey-api/client-fetch",
      baseUrl: false,
      throwOnError: true,
    },
    "@hey-api/typescript",
    "zod",
    {
      name: "@hey-api/sdk",
      responseStyle: "data",
    },
  ],
});
