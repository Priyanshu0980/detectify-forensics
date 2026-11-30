FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=10000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p static/uploads static/ela_images static/pipeline /tmp/matplotlib && \
    chmod -R 777 static /tmp/matplotlib

EXPOSE 10000

CMD ["sh", "-c", "gunicorn app:app --preload --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 120"]
