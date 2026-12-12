# Food-101 classifier service (PDC Assignment 2, FA23-BCS-021)
# Build context must contain model/model.pt and model/metrics.json (downloaded
# from the Kaggle run by Jenkins) - they are baked into the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    MODEL_DIR=/app/model

WORKDIR /app

# CPU-only PyTorch keeps the image ~1 GB and the container well under 2 GB RAM.
# The +cpu wheels come from the PyTorch index, their dependencies from PyPI.
# These layers only change when the versions change, so rebuilds are fast.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch==2.7.1+cpu torchvision==0.22.1+cpu
COPY app/requirements.txt .
RUN pip install -r requirements.txt

COPY app/main.py .
# the trained model and its metrics (changes on every deployment)
COPY model/model.pt model/metrics.json /app/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/accuracy', timeout=4)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
