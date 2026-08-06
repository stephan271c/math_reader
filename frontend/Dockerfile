# Math Reader frontend — production Next.js image.
#
# Multi-stage build: install deps + build in a full Node image, then copy only
# the standalone server output into a slim runtime. `next.config.mjs` does not
# enable `output: 'standalone'`, so we ship the full .next build plus node_modules
# (prod deps only). Switching to standalone would shrink this further but requires
# a config change; left as a documented optimization.

# ---------- deps ----------
FROM node:24-bookworm-slim AS deps
WORKDIR /app

# pnpm is pinned via packageManager in package.json (pnpm@11.18.0). Enable it
# through corepack so the exact version from the lockfile is used.
RUN corepack enable

# Copy only lockfile + manifest so the install layer caches on dependency
# changes, not source changes.
COPY frontend/package.json frontend/pnpm-lock.yaml ./

RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile

# ---------- builder ----------
FROM node:24-bookworm-slim AS builder
WORKDIR /app
RUN corepack enable

COPY --from=deps /app/node_modules ./node_modules
COPY frontend/package.json frontend/pnpm-lock.yaml ./
COPY frontend/ ./

# NEXT_PUBLIC_API_URL is baked into the client bundle at build time
# (frontend/src/lib/chat/config.ts reads it). Point it at the public backend URL.
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}

# The generated OpenAPI client (.openapi/backend.json, src/lib/api-client) is
# committed to the repo, so no schema fetch is needed at build time.
RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm build

# ---------- runtime ----------
FROM node:24-bookworm-slim AS runtime
WORKDIR /app

ENV NODE_ENV=production

RUN groupadd --system --gid 1001 nextjs \
    && useradd --system --uid 1001 --gid nextjs nextjs

COPY --from=builder --chown=nextjs:nextjs /app/.next ./.next
COPY --from=builder --chown=nextjs:nextjs /app/public ./public
COPY --from=builder --chown=nextjs:nextjs /app/node_modules ./node_modules
COPY --from=builder --chown=nextjs:nextjs /app/package.json ./package.json

USER nextjs

EXPOSE 3000

CMD ["node_modules/.bin/next", "start", "-H", "0.0.0.0", "-p", "3000"]
