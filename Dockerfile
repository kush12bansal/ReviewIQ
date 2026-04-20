FROM python:3.12-slim-bookworm

# ── System deps ───────────────────────────────────────────────────────────────
RUN rm -rf /var/lib/apt/lists/* \
    && apt-get \
        -o Acquire::AllowInsecureRepositories=true \
        -o Acquire::AllowDowngradeToInsecureRepositories=true \
        -o APT::Get::AllowUnauthenticated=true \
        update \
    && apt-get install -y --no-install-recommends --allow-unauthenticated \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── pip + uv ──────────────────────────────────────────────────────────────────
RUN pip install --no-cache-dir --timeout=300 uv

WORKDIR /app

# ── Python deps ───────────────────────────────────────────────────────────────
# Strip CUDA/GPU/triton packages — not needed on Azure CPU VM
# This avoids downloading 400MB+ nvidia packages that timeout on slow networks
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes -o /tmp/requirements.txt \
    && grep -viE "^(nvidia|cuda|triton)" /tmp/requirements.txt > /tmp/req_cpu.txt \
    && pip install --no-cache-dir --timeout=300 --retries=5 -r /tmp/req_cpu.txt \
    && pip install --no-cache-dir --timeout=300 --retries=5 \
        fastmcp \
        langchain-mcp-adapters \
        langsmith

# ── App source ────────────────────────────────────────────────────────────────
COPY agents/  ./agents/
COPY api/     ./api/
COPY config/  ./config/
COPY db/      ./db/
COPY prompts/ ./prompts/
COPY rag/     ./rag/
COPY tools/   ./tools/
COPY ui/      ./ui/
COPY main.py  ./

# data/ is NOT copied — it is mounted as a volume at runtime
# This keeps the image small and data stays on the Azure VM disk
RUN mkdir -p data/chroma_store data/processed

# ── Pre-download BGE embedding model at build time ────────────────────────────
# Bakes the 1.3GB model into the image so containers start instantly
# No HuggingFace network calls needed at runtime
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
print('Downloading BAAI/bge-large-en-v1.5 ...'); \
SentenceTransformer('BAAI/bge-large-en-v1.5'); \
print('Model cached successfully.')"

# ── Runtime environment ───────────────────────────────────────────────────────
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
# Disable all HuggingFace network calls at runtime — use only cached model
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
