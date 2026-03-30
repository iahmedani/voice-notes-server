FROM python:3.12-slim
WORKDIR /app

# Install ffmpeg with dev libs (needed by torchcodec) and curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswresample-dev \
    curl && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y torchcodec 2>/dev/null; true

COPY server.py server.py
COPY diarization.py diarization.py

# Optimize CPU inference and suppress torchcodec warnings
ENV OMP_NUM_THREADS=4
ENV PYTHONWARNINGS="ignore::UserWarning"

EXPOSE 5678
HEALTHCHECK --interval=30s --timeout=10s CMD curl -f http://localhost:5678/health || exit 1
CMD ["python", "server.py", "--backend", "faster-whisper", "--host", "0.0.0.0", "--port", "5678"]
