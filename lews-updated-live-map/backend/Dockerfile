# requirements.txt pins numpy 2.2.1 / torch 2.6.0 and documents Python 3.13.
# The image used to be python:3.10-slim, which does not match what the project
# is developed and tested against.
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Build toolchain for any sdist that still needs compiling; libgomp is required
# by torch and scikit-learn at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data/raw /app/data/processed /app/data/models /app/data/cache \
             /app/data/satellite_cache/live /app/data/satellite_cache/train

# Run unprivileged.
RUN useradd --create-home --uid 10001 lews && chown -R lews:lews /app
USER lews

EXPOSE 8000

# ONE worker on purpose.
#
# This process keeps shared state in memory: the loaded torch models, the
# bounded weather/seismic caches, the risk-grid index, the alert cooldown map
# and the WebSocket connection set. With `--workers 4` each worker had its own
# copy, so an alert cooldown recorded by one worker did not stop another from
# dialling, and a WebSocket broadcast only reached the clients that happened to
# land on the same worker. Alerts/settings/reports are on disk and therefore
# shared, but the in-memory state is not — scale out behind a load balancer with
# shared Redis/Postgres before raising this.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
