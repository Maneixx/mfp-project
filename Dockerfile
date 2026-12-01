FROM python:3.12-trixie

WORKDIR /app

COPY app app
COPY src src
COPY README.md README.md
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock

#install uv on gcr virtual machine
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_NO_DEV=1 \
    UV_FROZEN=1

RUN uv sync

CMD ["uv", "run", "uvicorn", "app.fast:app", "--host", "0.0.0.0", "--port", "8080"]
