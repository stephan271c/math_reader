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
    {
      name: "zod",
      $resolvers: {
        object(ctx) {
          const { additionalProperties } = ctx.schema;
          // The parser normalizes OpenAPI `additionalProperties: false` to
          // `never`; preserve that closure in the generated runtime schema.
          if (additionalProperties && additionalProperties.type === "never") {
            return ctx
              .$(ctx.plugin.imports.z)
              .attr("strictObject")
              .call(ctx.nodes.shape(ctx));
          }
          return ctx.nodes.base(ctx);
        },
      },
    },
    {
      name: "@hey-api/sdk",
      responseStyle: "data",
    },
  ],
});
