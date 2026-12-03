# syntax=docker/dockerfile:1

FROM python:3.11-slim

# Unbuffered logs, no .pyc files, and no pip cache keep the image small and the
# container logs live. HF_HOME pins where the embedding model is cached so the
# same path is used at build time and at runtime.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf-cache \
    PORT=8000

WORKDIR /app

# Run as a non-root user (never run a public web app as root).
RUN useradd --create-home --uid 10001 appuser

# Install the CPU-only PyTorch build first. This avoids pulling the much larger
# CUDA wheels that the default PyPI torch package ships on Linux.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first request is fast and the
# container does not need to download it at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=appuser:appuser . .

# Create the persistent data directory and hand ownership of the app tree to the
# unprivileged user.
RUN mkdir -p /app/data /opt/hf-cache && chown -R appuser:appuser /app /opt/hf-cache

USER appuser

EXPOSE 8000

# The app builds its Flask app as `app:app`; serve it with Waitress, not the
# development server. The listen port follows the PORT environment variable so
# Azure App Service (which injects its own PORT) can route traffic correctly.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/', timeout=4)"

CMD ["sh", "-c", "exec waitress-serve --listen=0.0.0.0:${PORT} app:app"]
