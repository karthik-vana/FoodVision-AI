FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HOME=/home/user
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock && pip check
COPY config.py .
COPY data/labels.json data/
COPY scripts/fetch.py scripts/
RUN python -m scripts.fetch clip siglip && chmod 644 models/*.onnx
COPY data/ data/
COPY utils/ utils/
COPY static/ static/
COPY templates/ templates/
COPY app.py .
RUN chmod -R a+rX /app
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --start-period=60s --timeout=5s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/ready',timeout=4)"]
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "90"]
