import assert from "node:assert/strict";
import test from "node:test";

import { LOCAL_API_URL, resolvePublicApiUrl } from "@/lib/chat/config";
import { registerTestModuleStubs } from "@/test/module-hooks";

test("public API configuration uses the browser-visible address", () => {
  assert.equal(
    resolvePublicApiUrl("  https://browser-api.test:8443/base///  "),
    "https://browser-api.test:8443/base",
  );
});

test("public API configuration defaults to host FastAPI", () => {
  assert.equal(resolvePublicApiUrl("", "development"), LOCAL_API_URL);
});

test("public API configuration rejects missing production configuration", () => {
  assert.throws(
    () => resolvePublicApiUrl("", "production"),
    /NEXT_PUBLIC_API_URL is required in production/,
  );
});

test("public API configuration rejects unusable URLs", () => {
  assert.throws(
    () => resolvePublicApiUrl("not a URL", "development"),
    /absolute HTTP\(S\) URL/,
  );
  assert.throws(
    () => resolvePublicApiUrl("file:///tmp/backend", "development"),
    /http: or https: protocol/,
  );
  assert.throws(
    () =>
      resolvePublicApiUrl("https://user:secret@backend.test", "development"),
    /must not contain credentials/,
  );
  assert.throws(
    () => resolvePublicApiUrl("https://backend.test?tenant=a", "development"),
    /must not contain a query or fragment/,
  );
  assert.throws(
    () => resolvePublicApiUrl("https://backend.test?", "development"),
    /must not contain a query or fragment/,
  );
  assert.throws(
    () => resolvePublicApiUrl("https://backend.test#", "development"),
    /must not contain a query or fragment/,
  );
});

test("server API configuration normalizes the internal transport", async (t) => {
  const hooks = registerTestModuleStubs({ serverOnly: true });
  t.after(() => {
    hooks.deregister();
  });
  const { serverBackendUrl } = await import("@/lib/server/backend-url");

  assert.equal(
    serverBackendUrl(" http://backend:8000/api/// ", "production"),
    "http://backend:8000/api",
  );
});

test("server API configuration defaults to public transport in development", async (t) => {
  const hooks = registerTestModuleStubs({ serverOnly: true });
  t.after(() => hooks.deregister());
  const { serverBackendUrl } = await import("@/lib/server/backend-url");

  assert.equal(
    serverBackendUrl("", "development", "http://localhost:8123"),
    "http://localhost:8123",
  );
});

test("server API configuration rejects missing production configuration", async (t) => {
  const hooks = registerTestModuleStubs({ serverOnly: true });
  t.after(() => hooks.deregister());
  const { serverBackendUrl } = await import("@/lib/server/backend-url");

  assert.throws(
    () => serverBackendUrl("", "production"),
    /MATH_READER_INTERNAL_API_URL is required in production/,
  );
});

test("server API configuration rejects unusable URLs", async (t) => {
  const hooks = registerTestModuleStubs({ serverOnly: true });
  t.after(() => hooks.deregister());
  const { serverBackendUrl } = await import("@/lib/server/backend-url");

  assert.throws(
    () => serverBackendUrl("not a URL", "production"),
    /absolute HTTP\(S\) URL/,
  );
  assert.throws(
    () => serverBackendUrl("ftp://backend.test", "production"),
    /http: or https: protocol/,
  );
  assert.throws(
    () => serverBackendUrl("http://user:secret@backend.test", "production"),
    /must not contain credentials/,
  );
  assert.throws(
    () => serverBackendUrl("http://backend.test#fragment", "production"),
    /must not contain a query or fragment/,
  );
  assert.throws(
    () => serverBackendUrl("http://backend.test?", "production"),
    /must not contain a query or fragment/,
  );
  assert.throws(
    () => serverBackendUrl("http://backend.test#", "production"),
    /must not contain a query or fragment/,
  );
});
