# syntax=docker/dockerfile:1
FROM python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

ARG WHEELHOUSE_MANIFEST_SHA256

COPY requirements-container.lock .
RUN --mount=type=bind,from=wheelhouse,target=/wheelhouse,ro \
    test -n "$WHEELHOUSE_MANIFEST_SHA256" \
    && echo "$WHEELHOUSE_MANIFEST_SHA256  /wheelhouse/wheelhouse.sha256" \
        | sha256sum -c - \
    && (cd /wheelhouse && sha256sum -c wheelhouse.sha256) \
    && pip install --no-cache-dir --no-index --find-links=/wheelhouse \
        -r requirements-container.lock \
    && groupadd --gid 10001 bodyengine \
    && useradd --uid 10001 --gid 10001 --no-create-home \
        --home-dir /nonexistent --shell /usr/sbin/nologin bodyengine

COPY . .

EXPOSE 8000

USER 10001:10001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
