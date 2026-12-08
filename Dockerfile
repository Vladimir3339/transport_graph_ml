FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data /app/artifacts/predictions

COPY requirements.lock pyproject.toml README.md ./
COPY tgml ./tgml
COPY static ./static
COPY configs ./configs
COPY fixtures ./fixtures

RUN pip install --no-cache-dir -r requirements.lock \
    && pip install --no-cache-dir --no-deps . \
    && cp fixtures/smoke_roads.geojsonl /data/roads.geojsonl \
    && chown -R appuser:appuser /app /data

COPY models/street_params.joblib ./models/street_params.joblib
RUN chown appuser:appuser /app/models/street_params.joblib

USER appuser

ENV ROADS_PATH=/data/roads.geojsonl
ENV MODEL_PATH=/app/models/street_params.joblib

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["python", "-m", "uvicorn", "tgml.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
