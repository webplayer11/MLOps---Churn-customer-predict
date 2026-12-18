# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 AS uv
FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS dependencies
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --python /usr/local/bin/python

FROM base AS runtime
ARG TELCO_GIT_REVISION=unknown
LABEL org.opencontainers.image.revision=$TELCO_GIT_REVISION
ENV PATH="/opt/venv/bin:$PATH" \
    HOME=/home/telco \
    TELCO_ROOT=/var/lib/telco \
    TELCO_GIT_REVISION=$TELCO_GIT_REVISION \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    ZENML_ANALYTICS_OPT_IN=false \
    DO_NOT_TRACK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
RUN groupadd --gid 10001 telco \
    && useradd --uid 10001 --gid 10001 --create-home telco \
    && install -d -o telco -g telco /var/lib/telco /var/lib/mlflow
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY src/api.py src/artifact_storage.py src/deployment_seed.py src/job_store.py src/local_worker.py src/mlops_monitor.py src/mlops_pipelines.py src/mlops_registry.py src/model_switch.py ./
USER 10001:10001
CMD ["uvicorn", "api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
