FROM python:3.11-slim

WORKDIR /app
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY app /app/app
COPY model.onnx metrics.json /app/
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "/app/app/app.py"]
