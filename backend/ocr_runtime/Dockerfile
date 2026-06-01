FROM vllm/vllm-openai:v0.19.0-ubuntu2404

ARG TRANSFORMERS_VERSION="5.5.0"

RUN uv pip install --system "transformers==${TRANSFORMERS_VERSION}"

COPY serve_glmocr.sh /usr/local/bin/serve_glmocr
RUN chmod +x /usr/local/bin/serve_glmocr

ENTRYPOINT ["/usr/local/bin/serve_glmocr"]
