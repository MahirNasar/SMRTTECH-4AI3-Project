# Demo API: the frozen CNN (NumPy, no torch) + the KNN, served by FastAPI.
# Built from the repository root (see docker-compose.yml); the data folder is mounted at /data at run time.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    DATA_DIR=/data \
    MODEL_DIR=/app/model

WORKDIR /app
COPY demo/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only the NumPy-only parts of the nbacnn package: the channel layout and the frozen inference engine.
COPY cnn/src/nbacnn/__init__.py cnn/src/nbacnn/schema.py cnn/src/nbacnn/frozen.py nbacnn/
COPY demo/api/app app
COPY demo/api/model model

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
