# syntax=docker/dockerfile:1
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY mcc_classifier.py mcc_service.py mcc_extended_categories.csv ./

EXPOSE 8000

ENV PORT=8000

CMD ["sh", "-c", "python mcc_service.py --host 0.0.0.0 --port ${PORT}"]


