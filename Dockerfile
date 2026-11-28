# Profiloe / TalentLens web app. Works on any Docker host (Render, Koyeb, Cloud Run, a VM...).
# MiniLM runs on ONNX Runtime, so the image needs no PyTorch and the app uses about 430 MB of memory.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 TALENTLENS_EMBED_BACKEND=onnx PORT=8000
WORKDIR /app

COPY deploy/requirements-deploy.txt deploy/requirements-deploy.txt
RUN pip install --no-cache-dir -r deploy/requirements-deploy.txt

COPY . .
RUN pip install --no-cache-dir --no-deps -e . && python deploy/fetch_onnx.py

EXPOSE 8000
CMD ["sh", "-c", "uvicorn talentlens.api.app:app --host 0.0.0.0 --port ${PORT}"]
