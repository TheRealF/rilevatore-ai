# Il rilevatore come servizio HTTP, con i modelli dentro l'immagine.
#
#   docker build -t rilevatore-ai .
#   docker run -p 8047:8000 rilevatore-ai
#
# Sulle CPU con AVX-512 BF16 (AMD Zen 4, Intel Sapphire Rapids) conviene
# -e RILEVATORE_PRECISIONE=bf16: metà tempo e metà memoria, misure uguali entro
# l'1%. Sulle altre CPU il bf16 è emulato e va più piano: resta fp32.
FROM python:3.12-slim

WORKDIR /app

# curl: HEALTHCHECK.
RUN apt-get update && apt-get install -y curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch dall'indice CPU: la ruota CUDA peserebbe qualche GB per una GPU che qui non serve.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir '.[server]'

# I due modelli dentro l'immagine: senza, il primo utente dopo ogni ricreazione
# del container aspetterebbe due download da Hugging Face (circa 1 GB).
ENV HF_HOME=/models
RUN mkdir -p /models && python -c "\
from huggingface_hub import snapshot_download; \
[snapshot_download(m, allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.json']) \
 for m in ('Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct')]" \
    && du -sh /models
ENV HF_HUB_OFFLINE=1 RILEVATORE_CPU_THREADS=3

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "rilevatore_ai.server:app", "--host", "0.0.0.0", "--port", "8000"]
