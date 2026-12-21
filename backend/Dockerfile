FROM python:3.13-slim
WORKDIR /app
COPY cloud-requirements.txt ./
RUN python -m pip install --no-cache-dir -r cloud-requirements.txt
COPY __init__.py webrisk_service.py cloud_server.py ./backend/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65532:65532
CMD ["python", "-m", "backend.cloud_server"]
