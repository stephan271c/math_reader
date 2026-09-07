# Math Reader frontend — production Next.js image.
#
# Multi-stage build: install and build with the locked toolchain, then copy the
# framework-traced standalone server and static/public assets into the runtime.

# ---------- deps ----------
FROM node:24-bookworm-slim AS deps
WORKDIR /app

# pnpm is pinned via packageManager in package.json. Enable it through corepack
# so the exact repository version is used.
RUN corepack enable

# Copy the dependency configuration, including workspace overrides and build
# permissions, so source changes do not invalidate the frozen install layer.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./

RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile

# ---------- builder ----------
FROM node:24-bookworm-slim AS builder
WORKDIR /app
ENV NODE_ENV=production
RUN corepack enable

COPY --from=deps /app/node_modules ./node_modules
COPY package.json pnpm-lock.yaml ./
COPY . ./

# NEXT_PUBLIC_API_URL is baked into the client bundle at build time
# (frontend/src/lib/chat/config.ts reads it). Point it at the public backend URL.
ARG NEXT_PUBLIC_API_URL
RUN test -n "$NEXT_PUBLIC_API_URL" || \
    (echo "NEXT_PUBLIC_API_URL build argument is required" >&2 && exit 1)
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}

# The generated OpenAPI client (.openapi/backend.json, src/lib/api-client) is
# committed to the repo, so no schema fetch is needed at build time.
RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm build

# ---------- runtime ----------
FROM node:24-bookworm-slim AS runtime
WORKDIR /app

ENV NODE_ENV=production \
    HOSTNAME=0.0.0.0 \
    PORT=3000

RUN groupadd --system --gid 1001 nextjs \
    && useradd --system --uid 1001 --gid nextjs nextjs \
    && install -d -o nextjs -g nextjs /app/.next

COPY --from=builder --chown=nextjs:nextjs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nextjs /app/.next/static ./.next/static
COPY --from=builder --chown=nextjs:nextjs /app/public ./public

USER nextjs

EXPOSE 3000

CMD ["node", "server.js"]
