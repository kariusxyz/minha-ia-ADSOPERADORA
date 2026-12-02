import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.baseline import BigramLanguageModel
from src.models.minigpt import MiniGPT


def carregar_modelo_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint não encontrado em: {ckpt_path}. Execute 'python3 src/training/train.py' primeiro."
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    tipo = cfg["tipo"]

    if tipo == "bigram":
        model = BigramLanguageModel(vocab_size=cfg["vocab_size"])
    elif tipo == "minigpt":
        model = MiniGPT(
            vocab_size=cfg["vocab_size"],
            d=cfg["d"],
            T=cfg["T"],
            L=cfg["L"],
            h=cfg["h"],
        )
    else:
        raise ValueError(f"Tipo de modelo inválido no checkpoint: {tipo}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def avaliar_perda_validacao(
    model: nn.Module,
    val_data: torch.Tensor,
    T: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[float, float]:
    """
    Avalia a Cross-Entropy Loss determinística percorrendo janelas contíguas
    de todo o tensor congelado val.pt (sem variação de amostragem aleatória).
    """
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")

    total_nll = 0.0
    total_tokens = 0

    passo = max(1, min(T, len(val_data) - 1))
    for inicio in range(0, len(val_data) - 1, passo):
        fim = min(inicio + passo, len(val_data) - 1)
        x = val_data[inicio:fim].unsqueeze(0).to(device)
        y = val_data[inicio + 1 : fim + 1].unsqueeze(0).to(device)

        logits = model(x)
        loss_soma = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
        total_nll += loss_soma.item()
        total_tokens += y.numel()

    val_loss = total_nll / max(1, total_tokens)
    val_ppl = math.exp(min(val_loss, 20.0))
    return val_loss, val_ppl


def verificar_estrutura_promocao(texto: str) -> bool:
    """
    Verifica se o SMS gerado apresenta elementos estruturais de oferta válida
    (franquia de dados, valor monetário ou chamada para ação) sem vazamento de código 2FA.
    """
    t = texto.lower()
    termos_ruido = ["nao compartilhe", "não compartilhe", "seu codigo", "seu código", "digite o pin"]
    if any(ruido in t for ruido in termos_ruido):
        return False

    tem_franquia = bool(re.search(r"\b\d+\s*(gb|mb|gigas)\b", t))
    tem_preco = bool(re.search(r"r\$\s*\d+", t))
    tem_cta = bool(
        re.search(
            r"\b(oferta|promo|bonus|bônus|aproveite|acesse|clique|recarregue|plano|flex|controle|ilimitad[ao])\b",
            t,
        )
    )

    criterios_atendidos = sum([tem_franquia, tem_preco, tem_cta])
    return criterios_atendidos >= 2


@torch.no_grad()
def avaliar_geracao_dominio(
    model: nn.Module,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: torch.device,
    seed: int,
    num_amostras: int = 20,
    max_new_tokens: int = 130,
    temperature: float = 0.75,
) -> tuple[float, list[dict]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompts_base = [
        "OFERTA ",
        "Aproveite ",
        "Recarregue ",
        "Venha ",
        "IMPERDIVEL ",
    ]

    def encode_seguro(s: str) -> list[int]:
        ids = [stoi[ch] for ch in s if ch in stoi]
        return ids if ids else [0]

    def decode(ids: list[int]) -> str:
        return "".join(itos[i] for i in ids)

    amostras = []
    validas = 0

    for i in range(num_amostras):
        prompt = prompts_base[i % len(prompts_base)]
        idx_inicial = torch.tensor([encode_seguro(prompt)], dtype=torch.long, device=device)
        idx_gerado = model.generate(idx_inicial, max_new_tokens=max_new_tokens, temperature=temperature)
        texto_completo = decode(idx_gerado[0].tolist())
        # Corta na primeira quebra de linha para isolar um único SMS gerado
        sms_gerado = texto_completo.splitlines()[0].strip()

        eh_valida = verificar_estrutura_promocao(sms_gerado)
        if eh_valida:
            validas += 1

        amostras.append(
            {
                "prompt": prompt,
                "texto": sms_gerado,
                "valida": eh_valida,
            }
        )

    taxa_validas = (validas / num_amostras) * 100.0
    return taxa_validas, amostras


def gerar_relatorio_markdown(resultados: list[dict], destino_md: Path) -> None:
    base = resultados[0]
    completo = resultados[-1]

    reducao_loss = ((base["val_loss"] - completo["val_loss"]) / base["val_loss"]) * 100.0
    reducao_ppl = ((base["val_ppl"] - completo["val_ppl"]) / base["val_ppl"]) * 100.0
    hipotese_confirmada = completo["val_loss"] < base["val_loss"]

    linhas = [
        "# Relatório de Avaliação — Hipótese H1 (`results_h1.md`)",
        "",
        "## 1. Veredito da Hipótese H1",
        f"- **Status:** {'CONFIRMADA' if hipotese_confirmada else 'NÃO CONFIRMADA'}",
        (
            f"- **Ganho sobre o Baseline Bigram:** redução de **{reducao_loss:.2f}%** na `val_loss` "
            f"(`{base['val_loss']:.4f}` para `{completo['val_loss']:.4f}`) e redução de "
            f"**{reducao_ppl:.2f}%** na Perplexidade (`{base['val_ppl']:.2f}` para `{completo['val_ppl']:.2f}`)."
        ),
        "- **Conjunto de Validação:** avaliado de forma determinística sobre `data/processed/val.pt`.",
        "",
        "## 2. Tabela Comparativa dos Experimentos",
        "",
        "| Experimento | Arquitetura | Contexto (`T`) | Parâmetros | `val_loss` | Perplexidade (`PPL`) | Ofertas Válidas (%) | Tempo Treino (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in resultados:
        linhas.append(
            f"| `{r['experimento']}` | {r['descricao']} | {r['T']} | {r['num_params']:,} | "
            f"**{r['val_loss']:.4f}** | **{r['val_ppl']:.2f}** | {r['taxa_validas']:.1f}% | {r['train_time_sec']:.1f}s |"
        )

    linhas.extend(
        [
            "",
            "## 3. Comparação Qualitativa das Promoções Geradas (`temperature = 0.75`)",
            "",
        ]
    )

    for r in resultados:
        linhas.append(f"### {r['descricao']} (`{r['experimento']}`)")
        for idx, amostra in enumerate(r["amostras_destaque"], start=1):
            status_tag = "VÁLIDA" if amostra["valida"] else "INCOMPLETA"
            linhas.append(f"{idx}. **[{status_tag}]** `{amostra['texto']}`")
        linhas.append("")

    destino_md.parent.mkdir(parents=True, exist_ok=True)
    destino_md.write_text("\n".join(linhas), encoding="utf-8")


def main():
    with open(RAIZ / "params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    with open(RAIZ / params["data"]["vocab_path"], "r", encoding="utf-8") as f:
        vocab_info = json.load(f)

    vocab_size = vocab_info["vocab_size"]
    stoi = vocab_info["stoi"]
    itos = {int(k): v for k, v in vocab_info["itos"].items()}

    val_data = torch.load(RAIZ / params["data"]["val_tensor"], weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = params["seed"]

    descricoes = {
        "passo1_baseline": "Baseline Bigram",
        "passo2_minigpt_basico": "MiniGPT Curto (L=1, d=32, h=2)",
        "passo3_minigpt_completo": "MiniGPT Completo (L=3, d=64, h=4)",
    }

    resultados = []
    print("\n=== AVALIAÇÃO COMPARATIVA NO MESMO CONJUNTO DE VALIDAÇÃO (val.pt) ===")

    for nome_exp, cfg_exp in params["experimentos"].items():
        ckpt_path = RAIZ / cfg_exp["checkpoint"]
        model, ckpt = carregar_modelo_checkpoint(ckpt_path, device)

        val_loss, val_ppl = avaliar_perda_validacao(
            model=model,
            val_data=val_data,
            T=cfg_exp["T"],
            vocab_size=vocab_size,
            device=device,
        )

        taxa_validas, amostras = avaliar_geracao_dominio(
            model=model,
            stoi=stoi,
            itos=itos,
            device=device,
            seed=seed,
            num_amostras=20,
            max_new_tokens=130,
            temperature=0.75,
        )

        registro = {
            "experimento": nome_exp,
            "descricao": descricoes.get(nome_exp, cfg_exp["tipo"]),
            "T": cfg_exp["T"],
            "num_params": ckpt["num_params"],
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "taxa_validas": round(taxa_validas, 1),
            "train_time_sec": ckpt["train_time_sec"],
            "amostras_destaque": amostras[:3],
        }
        resultados.append(registro)

        print(
            f"{nome_exp:24s} | val_loss: {val_loss:.4f} | PPL: {val_ppl:6.2f} | "
            f"Ofertas válidas: {taxa_validas:5.1f}% | Params: {ckpt['num_params']:,}"
        )

    relatorio_md_path = RAIZ / "reports" / "results_h1.md"
    metricas_json_path = RAIZ / "reports" / "metrics" / "eval_h1.json"
    metricas_json_path.parent.mkdir(parents=True, exist_ok=True)

    gerar_relatorio_markdown(resultados, relatorio_md_path)
    with open(metricas_json_path, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print(f"\nRelatório Markdown salvo em : {relatorio_md_path}")
    print(f"Métricas JSON salvas em     : {metricas_json_path}")


if __name__ == "__main__":
    main()