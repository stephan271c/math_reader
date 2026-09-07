import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";
import reactRefresh from "eslint-plugin-react-refresh";

export default defineConfig([
  ...nextVitals,
  ...nextTs,
  globalIgnores([
    ".next/**",
    "out/**",
    "build/**",
    "dist/**",
    "dist-ssr/**",
    "next-env.d.ts",
    "playwright-report/**",
    "playwright-report-*/**",
    "test-results/**",
    "test-results-*/**",
  ]),
  {
    files: ["**/*.{ts,tsx}"],
    languageOptions: {
      parserOptions: {
        projectService: true,
      },
    },
    plugins: {
      "react-refresh": reactRefresh,
    },
    rules: {
      "@typescript-eslint/no-deprecated": "error",
      "@typescript-eslint/no-explicit-any": 0,
      "@typescript-eslint/no-unused-vars": [
        "warn",
        { args: "none", argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
      ],
      "react-hooks/immutability": "warn",
      "react-hooks/refs": "warn",
      "react-hooks/set-state-in-effect": "warn",
      "react/no-unescaped-entities": "warn",
      "react-refresh/only-export-components": [
        "warn",
        { allowConstantExport: true },
      ],
    },
  },
  {
    files: ["src/lib/api-client/**"],
    rules: {
      // Generated generics carry their own targeted unused-variable directives.
      "@typescript-eslint/no-unused-vars": ["warn", { args: "none" }],
    },
  },
  {
    // Next handles metadata and route configuration exports during Fast Refresh.
    files: ["src/app/**/{page,layout}.{ts,tsx}"],
    rules: {
      "react-refresh/only-export-components": [
        "warn",
        reactRefresh.configs.next.rules[
          "react-refresh/only-export-components"
        ][1],
      ],
    },
  },
  {
    files: ["src/**/*.{ts,tsx}"],
    ignores: [
      "src/**/*.test.{ts,tsx}",
      "src/lib/chat/threads/history-cache.ts",
    ],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          paths: [
            {
              importNames: ["SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY"],
              message:
                "Selected-history cache keys are owned by history-cache helpers.",
              name: "@/lib/chat/threads/history-cache",
            },
          ],
        },
      ],
    },
  },
]);
