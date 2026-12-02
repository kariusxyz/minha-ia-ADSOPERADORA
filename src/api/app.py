import json
import sys
import time
from pathlib import Path

import torch
import yaml
from flask import Flask, jsonify, render_template, request

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.minigpt import MiniGPT

app = Flask(__name__, template_folder="templates", static_folder="static")

# Carrega configurações, vocabulário e checkpoint treinado
with open(RAIZ / "params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

with open(RAIZ / params["data"]["vocab_path"], "r", encoding="utf-8") as f:
    vocab_info = json.load(f)

stoi: dict[str, int] = vocab_info["stoi"]
itos: dict[int, str] = {int(k): v for k, v in vocab_info["itos"].items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = RAIZ / params["experimentos"]["passo3_minigpt_completo"]["checkpoint"]

if not ckpt_path.exists():
    raise FileNotFoundError(
        f"Checkpoint não encontrado em {ckpt_path}. Execute 'python3 src/training/train.py' antes de iniciar a interface."
    )

ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
cfg = ckpt["config"]

modelo = MiniGPT(
    vocab_size=cfg["vocab_size"],
    d=cfg["d"],
    T=cfg["T"],
    L=cfg["L"],
    h=cfg["h"],
).to(device)
modelo.load_state_dict(ckpt["model_state_dict"])
modelo.eval()


def encode_seguro(texto: str) -> list[int]:
    ids = [stoi[ch] for ch in texto if ch in stoi]
    if not ids:
        fallback = stoi.get(" ", 0)
        return [fallback]
    return ids


def decode(ids: list[int]) -> str:
    return "".join(itos[i] for i in ids)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/gerar", methods=["POST"])
def gerar_sms():
    dados = request.get_json(silent=True) or {}
    prompt = str(dados.get("prompt", "")).strip()

    if not prompt:
        return jsonify({"erro": "Digite uma palavra-chave ou início de oferta."}), 400

    # Adiciona espaço final se o usuário digitou apenas uma palavra solta
    prompt_modelo = prompt if prompt.endswith(" ") else prompt + " "

    try:
        temperature = float(dados.get("temperature", 0.75))
        temperature = max(0.2, min(1.5, temperature))
    except (TypeError, ValueError):
        temperature = 0.75

    max_tokens = max(20, min(160 - len(prompt_modelo), 140))

    inicio = time.perf_counter()
    with torch.no_grad():
        idx_inicial = torch.tensor([encode_seguro(prompt_modelo)], dtype=torch.long, device=device)
        idx_saida = modelo.generate(
            idx_inicial,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )
    tempo_ms = round((time.perf_counter() - inicio) * 1000, 1)

    texto_completo = decode(idx_saida[0].tolist())
    # Isola a primeira mensagem completa (até a primeira quebra de linha)
    sms_limpo = texto_completo.splitlines()[0].strip()

    return jsonify(
        {
            "sms": sms_limpo,
            "caracteres": len(sms_limpo),
            "tempo_ms": tempo_ms,
            "dispositivo": str(device),
        }
    )


if __name__ == "__main__":
    print(f"Servidor MiniGPT rodando em http://127.0.0.1:5000 | Dispositivo: {device}")
    app.run(host="127.0.0.1", port=5000, debug=False)