import { defineConfig } from "@hey-api/openapi-ts";

export default defineConfig({
  input: ".openapi/backend.json",
  output: {
    clean: true,
    path: "src/lib/api-client",
    postProcess: [],
  },
  parser: {
    filters: {
      tags: {
        exclude: ["observability"],
      },
    },
  },
  plugins: [
    // The fetch client runtime is intentionally bundled into the generated
    // client/core folders, so @hey-api/client-fetch is not a package dependency.
    "@hey-api/client-fetch",
    "@hey-api/typescript",
    {
      name: "@hey-api/sdk",
      responseStyle: "data",
    },
  ],
});
