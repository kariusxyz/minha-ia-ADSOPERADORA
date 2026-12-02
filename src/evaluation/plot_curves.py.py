import json
from pathlib import Path

import matplotlib

# Usa backend sem interface gráfica para evitar erro de display em servidores/terminais
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    raiz = Path(__file__).resolve().parents[2]
    curvas_path = raiz / "reports" / "training_curves.json"
    saida_png = raiz / "reports" / "figures" / "comparacao_val_loss_h1.png"
    saida_png.parent.mkdir(parents=True, exist_ok=True)

    if not curvas_path.exists():
        raise FileNotFoundError(f"Arquivo de curvas não encontrado em: {curvas_path}")

    with open(curvas_path, "r", encoding="utf-8") as f:
        curvas = json.load(f)

    config_visual = {
        "passo1_baseline": {
            "label": "Passo 1: Baseline Bigram (T=1)",
            "color": "#d95f02",
            "linestyle": "--",
            "marker": "s",
        },
        "passo2_minigpt_basico": {
            "label": "Passo 2: MiniGPT Curto (T=16, L=1, d=32)",
            "color": "#7570b3",
            "linestyle": "-.",
            "marker": "^",
        },
        "passo3_minigpt_completo": {
            "label": "Passo 3: MiniGPT Completo (T=160, L=3, d=64)",
            "color": "#1b9e77",
            "linestyle": "-",
            "marker": "o",
        },
    }

    plt.figure(figsize=(10, 6))

    for chave, estilo in config_visual.items():
        if chave not in curvas or not curvas[chave]:
            print(f"Aviso: experimento '{chave}' não encontrado em {curvas_path.name}.")
            continue

        historico = curvas[chave]
        steps = [ponto["step"] for ponto in historico]
        val_losses = [ponto["val_loss"] for ponto in historico]

        plt.plot(
            steps,
            val_losses,
            label=estilo["label"],
            color=estilo["color"],
            linestyle=estilo["linestyle"],
            marker=estilo["marker"],
            linewidth=2.2,
            markersize=6,
        )

        # Destaca o menor val_loss atingido por cada modelo
        melhor_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
        plt.annotate(
            f"{val_losses[melhor_idx]:.3f}",
            xy=(steps[melhor_idx], val_losses[melhor_idx]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=estilo["color"],
        )

    plt.title("Hipótese H1 — Comparação da Val Loss por Arquitetura e Contexto", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Passo de Treinamento (step)", fontsize=11)
    plt.ylabel("Validation Cross-Entropy Loss (val_loss)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()

    plt.savefig(saida_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gráfico comparativo salvo com sucesso em: {saida_png}")


if __name__ == "__main__":
    main()