import inspect
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.baseline import BigramLanguageModel
from src.models.minigpt import MiniGPT

CKPT_PADRAO = RAIZ / "models" / "minigpt_completo.pt"
VOCAB_PADRAO = RAIZ / "data" / "processed" / "vocab.json"


def carregar_artefatos(
    ckpt_path: Path = CKPT_PADRAO,
    vocab_path: Path = VOCAB_PADRAO,
    device: str = "cpu",
):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_info = json.load(f)

    stoi: dict[str, int] = vocab_info["stoi"]
    itos: dict[int, str] = {int(k): v for k, v in vocab_info["itos"].items()}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    if cfg["tipo"] == "bigram":
        model = BigramLanguageModel(vocab_size=cfg["vocab_size"])
    else:
        kwargs = {
            "vocab_size": cfg["vocab_size"],
            "d": cfg["d"],
            "T": cfg["T"],
            "L": cfg["L"],
            "h": cfg["h"],
        }
        if "dropout" in inspect.signature(MiniGPT.__init__).parameters:
            kwargs["dropout"] = cfg.get("dropout", 0.15)
        model = MiniGPT(**kwargs)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, stoi, itos, cfg


# Carrega o modelo e o vocabulário uma única vez na importação
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, STOI, ITOS, CONFIG = carregar_artefatos(device=DEVICE)


@torch.inference_mode()
def predict(
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.65,
    top_k: int = 12,
    repetition_penalty: float = 1.15,
    greedy: bool = False,
    seed: int | None = 42,
) -> str:
    """
    Recebe uma palavra-chave ou início de frase e retorna uma oferta SMS.

    - greedy=True: 100% determinístico (escolhe sempre o caractere de maior probabilidade).
    - seed=42 (padrão): amostrado com temperatura, mas 100% reproduzível para o mesmo prompt.
    - seed=None: gera variações novas a cada chamada (ideal para o botão 'Gerar' no chat).
    """
    if seed is not None:
        torch.manual_seed(seed)

    texto_base = prompt.strip()
    if not texto_base:
        texto_base = "OFERTA "
    elif not texto_base.endswith(" "):
        texto_base += " "

    ids = [STOI[ch] for ch in texto_base if ch in STOI]
    if not ids:
        ids = [STOI.get(" ", 0)]

    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    janela_max = CONFIG["T"]
    limite_tokens = min(max_new_tokens, max(10, janela_max - len(ids)))

    for _ in range(limite_tokens):
        idx_cond = idx[:, -janela_max:]
        logits = MODEL(idx_cond)[:, -1, :]

        if repetition_penalty != 1.0 and idx_cond.size(1) > 1:
            recentes = set(idx_cond[0, -12:].tolist())
            for token_id in recentes:
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty

        if greedy or temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                valores_top, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < valores_top[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_token], dim=1)

        # Interrompe imediatamente ao gerar quebra de linha (fim do SMS)
        if ITOS[next_token.item()] == "\n":
            break

    texto_final = "".join(ITOS[i] for i in idx[0].tolist())
    return texto_final.splitlines()[0].strip()


if __name__ == "__main__":
    # Comprova que chamadas repetidas com a mesma seed geram exatamente a mesma saída
    saida_1 = predict("OFERTA", seed=42)
    saida_2 = predict("OFERTA", seed=42)
    assert saida_1 == saida_2
    print("Inferência previsível validada com sucesso:")
    print(" ->", saida_1)