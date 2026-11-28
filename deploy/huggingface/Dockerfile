# Profiloe / TalentLens on a Hugging Face Docker Space.
# The Space repo only holds this file and README.md. The app itself is cloned from GitHub at build time,
# so GitHub stays the single source of truth (a rebuild of the Space picks up the latest main).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
WORKDIR /home/user/app

ARG REPO=https://github.com/kkcherryk/Campuspe_AIML.git
ARG REF=main
RUN git clone --depth 1 --branch $REF $REPO .

# CPU-only torch keeps the image small; versions match the ones the model was trained and tested with
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r deploy/requirements-deploy.txt \
 && pip install --no-cache-dir --user --no-deps -e .

# bake the MiniLM embedding model into the image so the first request doesn't download it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"

EXPOSE 7860
CMD ["uvicorn", "talentlens.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
