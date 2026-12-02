import json
import sys
from pathlib import Path

import pytest
import torch

# Garante importação de 'src' independentemente de como o pytest for chamado
RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.baseline import BigramLanguageModel
from src.models.minigpt import MiniGPT


def test_bigram_output_shape():
    vocab_size = 80
    batch_size = 4
    seq_len = 32

    model = BigramLanguageModel(vocab_size=vocab_size)
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    out = model(x)

    assert out.shape == (batch_size, seq_len, vocab_size)


def test_minigpt_output_shape():
    vocab_size = 80
    batch_size = 4
    T = 160

    model = MiniGPT(vocab_size=vocab_size, d=64, T=T, L=3, h=4)
    x = torch.randint(0, vocab_size, (batch_size, T))
    out = model(x)

    assert out.shape == (batch_size, T, vocab_size)


def test_backward_creates_gradients():
    vocab_size = 80
    batch_size = 4
    T = 32

    model = MiniGPT(vocab_size=vocab_size, d=32, T=T, L=2, h=2)
    x = torch.randint(0, vocab_size, (batch_size, T))
    y = torch.randint(0, vocab_size, (batch_size, T))

    logits = model(x)
    loss = torch.nn.CrossEntropyLoss()(logits.reshape(-1, vocab_size), y.reshape(-1))
    loss.backward()

    # Verifica que todos os parâmetros treináveis receberam gradiente válido
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente ausente em: {name}"
        assert not torch.isnan(param.grad).any(), f"Gradiente NaN detectado em: {name}"


def test_causal_mask_prevents_future_leakage():
    """
    Garante que alterar tokens futuros (posições > t) não altera
    a previsão do modelo na posição atual t.
    """
    torch.manual_seed(42)
    vocab_size = 50
    T = 16

    model = MiniGPT(vocab_size=vocab_size, d=32, T=T, L=2, h=2)
    model.eval()

    x1 = torch.randint(0, vocab_size, (1, T))
    x2 = x1.clone()
    # Altera todos os tokens a partir do índice 6
    x2[0, 6:] = (x2[0, 6:] + 1) % vocab_size

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    # As previsões até a posição 5 devem ser idênticas
    assert torch.allclose(out1[:, :6, :], out2[:, :6, :], atol=1e-6)


def test_generate_inference_tokens():
    vocab_size = 80
    T = 32
    max_new_tokens = 25

    model = MiniGPT(vocab_size=vocab_size, d=32, T=T, L=1, h=2)
    model.eval()

    prompt_idx = torch.randint(0, vocab_size, (1, 5))
    generated = model.generate(prompt_idx, max_new_tokens=max_new_tokens, temperature=0.75)

    assert generated.shape == (1, 5 + max_new_tokens)
    assert generated.min().item() >= 0
    assert generated.max().item() < vocab_size


CKPT_PATH = RAIZ / "models" / "minigpt_completo.pt"
VOCAB_PATH = RAIZ / "data" / "processed" / "vocab.json"


@pytest.mark.skipif(
    not (CKPT_PATH.exists() and VOCAB_PATH.exists()),
    reason="Checkpoint treinado ou vocab.json ainda não disponíveis.",
)
def test_trained_checkpoint_inference():
    """
    Teste ponta a ponta: carrega o checkpoint salvo em models/minigpt_completo.pt,
    codifica um prompt real de operadora e valida a geração de texto.
    """
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab_info = json.load(f)

    stoi = vocab_info["stoi"]
    itos = {int(k): v for k, v in vocab_info["itos"].items()}

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]

    model = MiniGPT(
        vocab_size=cfg["vocab_size"],
        d=cfg["d"],
        T=cfg["T"],
        L=cfg["L"],
        h=cfg["h"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    prompt = "OFERTA "
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
    idx = torch.tensor([prompt_ids], dtype=torch.long)

    saida_ids = model.generate(idx, max_new_tokens=60, temperature=0.75)[0].tolist()
    texto_gerado = "".join(itos[i] for i in saida_ids)

    assert isinstance(texto_gerado, str)
    assert len(texto_gerado) == len(prompt_ids) + 60
    assert texto_gerado.startswith(prompt)