import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Garante que a raiz do projeto esteja no sys.path
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.inference import CONFIG, DEVICE, MODEL, STOI, predict


# =====================================================================
# 1. CONTRATO VERIFICÁVEL DE ENTRADA E SAÍDA (PYDANTIC SCHEMAS)
# =====================================================================
class GerarSMSRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=140,
        description="Palavra-chave ou início da oferta promocional.",
        examples=["OFERTA"],
    )
    max_new_tokens: int = Field(
        default=120,
        ge=10,
        le=160,
        description="Quantidade máxima de novos caracteres a gerar (entre 10 e 160).",
    )
    temperature: float = Field(
        default=0.65,
        ge=0.0,
        le=1.5,
        description="Controla a aleatoriedade (0.0 = determinístico; valores maiores = mais criativo).",
    )
    top_k: int = Field(
        default=12,
        ge=1,
        le=len(STOI),
        description="Filtra os K caracteres mais prováveis a cada passo.",
    )
    repetition_penalty: float = Field(
        default=1.15,
        ge=1.0,
        le=2.0,
        description="Penaliza caracteres repetidos nos últimos 12 passos.",
    )
    greedy: bool = Field(
        default=False,
        description="Se True, ignora amostragem e escolhe sempre o caractere mais provável.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description="Semente opcional para tornar a geração 100% reproduzível.",
    )

    @field_validator("prompt")
    @classmethod
    def validar_prompt_nao_vazio(cls, valor: str) -> str:
        limpo = valor.strip()
        if not limpo:
            raise ValueError("O campo 'prompt' não pode conter apenas espaços em branco.")
        caracteres_validos = [ch for ch in limpo if ch in STOI]
        if not caracteres_validos:
            raise ValueError(
                "Nenhum caractere do prompt pertence ao vocabulário treinado do MiniGPT."
            )
        return limpo


class MetadadosInferencia(BaseModel):
    modelo: str
    dispositivo: str
    contexto_maximo_T: int
    comprimento_caracteres: int
    dentro_limite_sms_padrao: bool
    latencia_ms: float
    modo_decodificacao: Literal["greedy", "seed_fixa", "estocastico"]
    caracteres_ignorados: list[str]


class GerarSMSResponse(BaseModel):
    prompt_entrada: str
    sms_gerado: str
    metadados: MetadadosInferencia


class HealthResponse(BaseModel):
    status: str
    modelo_carregado: bool
    dispositivo: str
    vocab_size: int
    contexto_maximo_T: int
    num_parametros: int


# =====================================================================
# 2. CICLO DE VIDA (CARREGAMENTO ÚNICO E WARM-UP)
# =====================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Executa uma inferência curta de aquecimento (warm-up) na subida da API
    _ = predict("OFERTA", max_new_tokens=10, greedy=True)
    app.state.modelo_pronto = True
    app.state.num_parametros = sum(p.numel() for p in MODEL.parameters())
    yield
    app.state.modelo_pronto = False


app = FastAPI(
    title="API MiniGPT - Gerador de Ofertas SMS",
    description=(
        "Serviço de inferência desacoplado para geração de mensagens promocionais "
        "em nível de caractere com contrato verificável via Pydantic."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Permite consumo por frontends separados (HTML/CSS/JS) ou aplicações externas
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# =====================================================================
# 3. ENDPOINTS DA API
# =====================================================================
@app.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
def health_check():
    return HealthResponse(
        status="ok",
        modelo_carregado=getattr(app.state, "modelo_pronto", False),
        dispositivo=str(DEVICE),
        vocab_size=CONFIG["vocab_size"],
        contexto_maximo_T=CONFIG["T"],
        num_parametros=getattr(app.state, "num_parametros", 0),
    )


@app.post("/api/v1/gerar", response_model=GerarSMSResponse, tags=["Inferência"])
def gerar_sms(payload: GerarSMSRequest):
    ignorados = sorted({ch for ch in payload.prompt if ch not in STOI})

    if payload.greedy or payload.temperature == 0.0:
        modo = "greedy"
    elif payload.seed is not None:
        modo = "seed_fixa"
    else:
        modo = "estocastico"

    inicio = time.perf_counter()
    try:
        texto_gerado = predict(
            prompt=payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_k=payload.top_k,
            repetition_penalty=payload.repetition_penalty,
            greedy=payload.greedy,
            seed=payload.seed,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Falha interna durante a inferência do modelo: {exc}",
        ) from exc

    latencia_ms = round((time.perf_counter() - inicio) * 1000, 2)

    return GerarSMSResponse(
        prompt_entrada=payload.prompt,
        sms_gerado=texto_gerado,
        metadados=MetadadosInferencia(
            modelo=f"MiniGPT (L={CONFIG['L']}, d={CONFIG['d']}, h={CONFIG['h']})",
            dispositivo=str(DEVICE),
            contexto_maximo_T=CONFIG["T"],
            comprimento_caracteres=len(texto_gerado),
            dentro_limite_sms_padrao=len(texto_gerado) <= 160,
            latencia_ms=latencia_ms,
            modo_decodificacao=modo,
            caracteres_ignorados=ignorados,
        ),
    )