FROM pgvector/pgvector:pg18-trixie

ARG TARGETARCH
ARG PG_TEXTSEARCH_VERSION=1.3.1
ARG PG_TEXTSEARCH_AMD64_SHA256=9f256dc7f082235d8fead7df361427e0a0344a9ee64662f3b50449eeb90bbc7c
ARG PG_TEXTSEARCH_ARM64_SHA256=62b6351a320c82dcf802d15704b6c282f2eb03df29ed9906d5c56fafc6c21b83

RUN set -eux; \
    case "${TARGETARCH}" in \
        amd64) pg_textsearch_sha256="${PG_TEXTSEARCH_AMD64_SHA256}" ;; \
        arm64) pg_textsearch_sha256="${PG_TEXTSEARCH_ARM64_SHA256}" ;; \
        *) echo "Unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    apt-get update; \
    apt-get install --yes --no-install-recommends ca-certificates curl unzip; \
    curl --fail --location --show-error \
        --output /tmp/pg_textsearch.zip \
        "https://github.com/timescale/pg_textsearch/releases/download/v${PG_TEXTSEARCH_VERSION}/pg-textsearch-v${PG_TEXTSEARCH_VERSION}-pg18-${TARGETARCH}.zip"; \
    echo "${pg_textsearch_sha256}  /tmp/pg_textsearch.zip" | sha256sum --check -; \
    unzip /tmp/pg_textsearch.zip -d /tmp/pg_textsearch; \
    apt-get install --yes --no-install-recommends \
        "/tmp/pg_textsearch/pg-textsearch-postgresql-18_${PG_TEXTSEARCH_VERSION}-1_${TARGETARCH}.deb"; \
    rm -rf /tmp/pg_textsearch /tmp/pg_textsearch.zip /var/lib/apt/lists/*
