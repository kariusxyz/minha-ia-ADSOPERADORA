FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Instala utilitário mínimo para o HEALTHCHECK do contêiner
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Instala PyTorch versão CPU (leve e ideal para modelos de ~170k parâmetros)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Instala FastAPI, Uvicorn e Pydantic
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copia apenas os módulos de inferência, vocabulário e checkpoint final
COPY src/models/ ./src/models/
COPY src/api/main.py ./src/api/main.py
COPY data/processed/vocab.json ./data/processed/vocab.json
COPY models/minigpt_completo.pt ./models/minigpt_completo.pt

# Executa com usuário sem privilégios de root (boa prática de segurança)
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
