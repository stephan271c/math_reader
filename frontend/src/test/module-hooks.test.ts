import assert from "node:assert/strict";
import test from "node:test";
import type { ResolveFnOutput, ResolveHookContext } from "node:module";

import {
  createCssModuleHooks,
  createTestModuleHooks,
  ensureCssModuleHooks,
  registerTestModuleStubs,
  testModuleStubUrls,
} from "./module-hooks";

const resolveContext: ResolveHookContext = {
  conditions: [],
  importAttributes: {},
  parentURL: import.meta.url,
};

test("test module hooks stub CSS without delegating", () => {
  const hooks = createCssModuleHooks();
  let nextCalls = 0;
  const result = hooks.resolve?.(
    "file:///tmp/component.css?theme=test",
    resolveContext,
    () => {
      nextCalls += 1;
      return { url: "file:///unexpected" };
    },
  );

  assert.deepEqual(result, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.css,
  });
  assert.equal(nextCalls, 0);
});

test("test module hooks resolve the next/image stub", () => {
  const hooks = createTestModuleHooks({ nextImage: true });
  let resolveCalls = 0;
  const resolved = hooks.resolve?.("next/image", resolveContext, () => {
    resolveCalls += 1;
    return { url: "file:///unexpected" };
  });
  assert.deepEqual(resolved, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.nextImage,
  });
  assert.equal(resolveCalls, 0);
});

test("test module hooks resolve the server-only marker", () => {
  const hooks = createTestModuleHooks({ serverOnly: true });
  let resolveCalls = 0;
  const resolved = hooks.resolve?.("server-only", resolveContext, () => {
    resolveCalls += 1;
    return { url: "file:///unexpected" };
  });
  assert.deepEqual(resolved, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.serverOnly,
  });
  assert.equal(resolveCalls, 0);
});

test("test module hooks resolve the scoped syntax-highlighter stub", () => {
  const hooks = createTestModuleHooks({ syntaxHighlighter: true });
  let nextCalls = 0;
  const result = hooks.resolve?.(
    "@/sections/chat/thread/syntax-highlighter",
    resolveContext,
    () => {
      nextCalls += 1;
      return { url: "file:///unexpected" };
    },
  );

  assert.deepEqual(result, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.syntaxHighlighter,
  });
  assert.equal(nextCalls, 0);
});

test("test module hooks delegate unmatched resolves exactly once", () => {
  const hooks = createTestModuleHooks({
    nextImage: true,
    serverOnly: true,
    syntaxHighlighter: true,
  });
  const delegatedResolve = {
    format: "module",
    url: "file:///delegated.ts",
  } satisfies ResolveFnOutput;
  let resolveCalls = 0;

  assert.equal(
    hooks.resolve?.("react", resolveContext, (specifier, context) => {
      resolveCalls += 1;
      assert.equal(specifier, "react");
      assert.equal(context, resolveContext);
      return delegatedResolve;
    }),
    delegatedResolve,
  );
  assert.equal(resolveCalls, 1);
});

test("specialized hooks delegate CSS to the permanent hook", () => {
  const hooks = createTestModuleHooks({ nextImage: true });
  const delegated = {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.css,
  } satisfies ResolveFnOutput;
  let nextCalls = 0;

  assert.equal(
    hooks.resolve?.("./component.css", resolveContext, (specifier, context) => {
      nextCalls += 1;
      assert.equal(specifier, "./component.css");
      assert.equal(context, resolveContext);
      return delegated;
    }),
    delegated,
  );
  assert.equal(nextCalls, 1);
});

test("registered test stubs stack over CSS hooks and deregister cleanly", async (t) => {
  const cssHooks = ensureCssModuleHooks();
  assert.equal(ensureCssModuleHooks(), cssHooks);

  const specializedHooks = registerTestModuleStubs({ nextImage: true });
  let specializedHooksRegistered = true;
  t.after(() => {
    if (specializedHooksRegistered) specializedHooks.deregister();
  });

  const stubbedImage = await import("next/image");
  assert.equal(typeof stubbedImage.default, "function");
  assert.equal("getImageProps" in stubbedImage, false);

  const cssWhileSpecialized = await import(
    new URL(
      "../app/globals.css?module-hooks=lifecycle-specialized",
      import.meta.url,
    ).href
  );
  assert.deepEqual(cssWhileSpecialized.default, {});

  specializedHooks.deregister();
  specializedHooksRegistered = false;

  const canonicalImage = await import("next/image");
  assert.notEqual(canonicalImage.default, stubbedImage.default);
  assert.equal(typeof canonicalImage.getImageProps, "function");

  const cssAfterCleanup = await import(
    new URL(
      "../app/globals.css?module-hooks=lifecycle-cleanup",
      import.meta.url,
    ).href
  );
  assert.deepEqual(cssAfterCleanup.default, {});
});
