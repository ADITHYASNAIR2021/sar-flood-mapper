# CPU-only image for the SAR Flood Mapper demo (INT8 ONNX). ~600 MB.
#   docker build -t sar-flood-mapper .
#   docker run --rm -p 7860:7860 sar-flood-mapper
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False MPLCONFIGDIR=/tmp/mpl

# Non-root user (Hugging Face Spaces convention: uid 1000)
RUN useradd -m -u 1000 app
WORKDIR /home/app

COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app app/ ./app/
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/')" || exit 1
CMD ["python", "app/demo.py"]
