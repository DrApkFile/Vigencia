# The site: HydraDB's own released image, with the Vigencia API and page added.
# HydraDB publishes this image from its release workflow on every v* tag.
FROM ghcr.io/hydra-db/hydradb:0.5.0

USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3 git ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN UV_PYTHON_DOWNLOADS=never uv sync --frozen --no-dev --extra site --python /usr/bin/python3
COPY scripts/hydradb_node.sh ./scripts/hydradb_node.sh
COPY app ./app

# Ubuntu 24.04's own uid 1000 user, which is the user Hugging Face Spaces run as.
USER 1000
ENV HOME=/home/ubuntu PORT=7860 PYTHONUNBUFFERED=1 RUST_LOG=warn
EXPOSE 7860
ENTRYPOINT []
CMD ["bash", "app/start.sh"]
