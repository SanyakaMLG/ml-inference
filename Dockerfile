FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app_baseline.py app_onnx.py app_dynamic_batch.py ./

COPY onnx_model/ ./onnx_model/

EXPOSE 8000