FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
ENV PYTHONPATH=/srv PYTHONUNBUFFERED=1 MODELS_DIR=/models

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --retries 10 -r requirements.txt

# Download the embedding, Whisper and Piper models at build time,
# so the first question isn't slow.
ARG WHISPER_MODEL=base.en
ARG PIPER_VOICE=en_US-lessac-medium
ENV WHISPER_MODEL=$WHISPER_MODEL PIPER_VOICE=$PIPER_VOICE
COPY app/__init__.py app/config.py app/download_models.py app/
RUN python -m app.download_models

COPY . .

EXPOSE 8501
CMD ["sh", "-c", "python -m app.ingest && exec streamlit run app/main.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false"]
