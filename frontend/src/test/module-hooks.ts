import {
  registerHooks,
  type ModuleHooks,
  type RegisterHooksOptions,
} from "node:module";

const NEXT_IMAGE_SPECIFIER = "next/image";
const NEXT_IMAGE_STUB_URL = "math-reader-test:next-image";
const NEXT_IMAGE_STUB_SOURCE =
  "export default function TestImage() { return null; }";
const SYNTAX_HIGHLIGHTER_SPECIFIER =
  "@/sections/chat/thread/syntax-highlighter";
const SYNTAX_HIGHLIGHTER_STUB_URL = new URL(
  "./syntax-highlighter-stub.tsx",
  import.meta.url,
).href;

export interface TestModuleStubOptions {
  nextImage?: boolean;
  syntaxHighlighter?: boolean;
}

function isCssModuleUrl(url: string): boolean {
  try {
    return new URL(url).pathname.endsWith(".css");
  } catch {
    return false;
  }
}

export function createTestModuleHooks(
  options: TestModuleStubOptions = {},
): RegisterHooksOptions {
  return {
    resolve(specifier, context, nextResolve) {
      if (options.nextImage && specifier === NEXT_IMAGE_SPECIFIER) {
        return {
          format: "module",
          shortCircuit: true,
          url: NEXT_IMAGE_STUB_URL,
        };
      }
      if (
        options.syntaxHighlighter &&
        specifier === SYNTAX_HIGHLIGHTER_SPECIFIER
      ) {
        return {
          format: "module",
          shortCircuit: true,
          url: SYNTAX_HIGHLIGHTER_STUB_URL,
        };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (isCssModuleUrl(url)) {
        return {
          format: "module",
          shortCircuit: true,
          source: "export default {};",
        };
      }
      if (options.nextImage && url === NEXT_IMAGE_STUB_URL) {
        return {
          format: "module",
          shortCircuit: true,
          source: NEXT_IMAGE_STUB_SOURCE,
        };
      }
      return nextLoad(url, context);
    },
  };
}

let cssModuleHooks: ModuleHooks | undefined;

/** CSS imports are harmlessly stubbed for the lifetime of the test process. */
export function ensureCssModuleHooks(): ModuleHooks {
  cssModuleHooks ??= registerHooks(createTestModuleHooks());
  return cssModuleHooks;
}

export function registerTestModuleStubs(
  options: TestModuleStubOptions,
): ModuleHooks {
  return registerHooks(createTestModuleHooks(options));
}

export const testModuleStubUrls = {
  nextImage: NEXT_IMAGE_STUB_URL,
  syntaxHighlighter: SYNTAX_HIGHLIGHTER_STUB_URL,
} as const;
