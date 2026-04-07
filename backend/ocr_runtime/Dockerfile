FROM vllm/vllm-openai:nightly

ARG TRANSFORMERS_VERSION="5.5.0"

RUN uv pip install --system "transformers==${TRANSFORMERS_VERSION}"

CMD ["zai-org/GLM-OCR", "--served-model-name", "glm-ocr", "--port", "8080", "--allowed-local-media-path", "/data", "--max-model-len", "16384", "--gpu-memory-utilization", "0.4"]
