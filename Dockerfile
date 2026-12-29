# One image for the API and the worker: they share all their code and differ only in the command.
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
COPY backend/pyproject.toml backend/
COPY backend/rewind backend/rewind
COPY backend/migrations backend/migrations
# Editable, so the code finds the migrations and the built frontend beside it.
# YOLO asks for the OpenCV build that opens windows, which needs system graphics libraries. The
# headless build is the same code without them.
RUN pip install --no-cache-dir -e backend \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless
COPY --from=frontend /build/dist frontend/dist
RUN useradd --create-home rewind && mkdir -p data/models && chown -R rewind data
USER rewind
# YOLO downloads its weights into the working directory.
ENV REWIND_YOLO_WEIGHTS=/app/data/models/yolov8s.pt \
    HF_HOME=/app/data/models \
    YOLO_CONFIG_DIR=/tmp
EXPOSE 8000
CMD ["uvicorn", "rewind.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
