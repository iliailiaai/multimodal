FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg bubblewrap libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-openrouter.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock
COPY requirements-tokenizer.lock /tmp/requirements-tokenizer.lock
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements-tokenizer.lock

COPY system-certificates.pem /tmp/system-certificates.pem
RUN cat /tmp/system-certificates.pem >> /etc/ssl/certs/ca-certificates.crt \
    && rm /tmp/system-certificates.pem
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    JINA_READER_MODE=authenticated

WORKDIR /app/OmniGAIA
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY requirements-openrouter.lock source_commit.txt ./
ARG RUN_UID=501
RUN useradd --uid ${RUN_UID} --create-home runner \
    && mkdir -p cache outputs && chown -R runner:runner /app
USER runner
ENTRYPOINT ["python", "src/run_mimo_experiment.py"]
