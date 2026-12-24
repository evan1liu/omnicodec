# Ready for Hugging Face Spaces (Docker SDK) or any cloud GPU host (RunPod / Fly / Railway)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ffmpeg libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY omnicodec ./omnicodec

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

ENV OMNI_PUBLIC_UI=1
EXPOSE 7860
CMD ["uvicorn", "omnicodec.server.app:app", "--host", "0.0.0.0", "--port", "7860"]
