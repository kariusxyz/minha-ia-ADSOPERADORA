import argparse
import copy
import inspect
import json
import math
import sys
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import yaml

# Garante que a raiz do projeto esteja no sys.path ao rodar diretamente via terminal
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.models.baseline import BigramLanguageModel
from src.models.minigpt import MiniGPT


def instanciar_modelo(cfg_exp: dict, vocab_size: int) -> nn.Module:
    tipo = cfg_exp["tipo"]
    if tipo == "bigram":
        return BigramLanguageModel(vocab_size=vocab_size)
    if tipo == "minigpt":
        kwargs = {
            "vocab_size": vocab_size,
            "d": cfg_exp["d"],
            "T": cfg_exp["T"],
            "L": cfg_exp["L"],
            "h": cfg_exp["h"],
        }
        # Passa dropout automaticamente se estiver definido no MiniGPT e/ou params.yaml
        sig = inspect.signature(MiniGPT.__init__)
        if "dropout" in sig.parameters:
            kwargs["dropout"] = cfg_exp.get("dropout", 0.15)
        return MiniGPT(**kwargs)
    raise ValueError(f"Tipo de modelo desconhecido no params.yaml: {tipo}")


def get_batch(
    source: torch.Tensor, T: int, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = max(1, len(source) - T - 1)
    starts = torch.randint(0, max_start, (batch_size,))
    X = torch.stack([source[i : i + T] for i in starts])
    Y = torch.stack([source[i + 1 : i + T + 1] for i in starts])
    return X.to(device), Y.to(device)


@torch.no_grad()
def estimar_metricas(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    T: int,
    batch_size: int,
    vocab_size: int,
    loss_fn: nn.Module,
    device: torch.device,
    eval_iters: int = 20,
) -> dict[str, float]:
    model.eval()
    resultados = {}
    for split, dados in [("train", train_data), ("val", val_data)]:
        perdas = []
        for _ in range(eval_iters):
            X, Y = get_batch(dados, T, batch_size, device)
            logits = model(X)
            loss = loss_fn(logits.reshape(-1, vocab_size), Y.reshape(-1))
            perdas.append(loss.item())
        media_loss = sum(perdas) / len(perdas)
        resultados[f"{split}_loss"] = media_loss
        resultados[f"{split}_ppl"] = math.exp(min(media_loss, 20.0))
    model.train()
    return resultados


def treinar_experimento(
    nome_exp: str,
    cfg_exp: dict,
    params: dict,
    device: torch.device,
) -> list[dict]:
    # Reinicia a semente antes de cada experimento para garantir reprodutibilidade
    torch.manual_seed(params["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(params["seed"])

    with open(RAIZ / params["data"]["vocab_path"], "r", encoding="utf-8") as f:
        vocab_info = json.load(f)
    vocab_size = vocab_info["vocab_size"]

    train_data = torch.load(RAIZ / params["data"]["train_tensor"], weights_only=True)
    val_data = torch.load(RAIZ / params["data"]["val_tensor"], weights_only=True)

    T = cfg_exp["T"]
    batch_size = cfg_exp["batch_size"]
    max_steps = cfg_exp["max_steps"]
    lr = cfg_exp["lr"]
    ckpt_path = RAIZ / cfg_exp["checkpoint"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    model = instanciar_modelo(cfg_exp, vocab_size).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    print("\n" + "=" * 72)
    print(f"EXPERIMENTO: {nome_exp} | Tipo: {cfg_exp['tipo']} | Parâmetros: {num_params:,}")
    print(f"Contexto T={T} | Batch={batch_size} | Steps={max_steps} | LR={lr}")
    print("=" * 72)

    # Inicia uma run rastreada pelo MLflow dentro de mlruns/
    with mlflow.start_run(run_name=nome_exp) as run:
        mlflow.set_tag("projeto", "minha-ia-ADSOPERADORA")
        mlflow.set_tag("hipotese", "H1")
        mlflow.set_tag("modelo_tipo", cfg_exp["tipo"])
        mlflow.set_tag("dispositivo", str(device))

        # Registra todos os hiperparâmetros do params.yaml e metadados do modelo
        hiperparams_log = {
            "seed": params["seed"],
            "split_ratio": params["split_ratio"],
            "vocab_size": vocab_size,
            "num_params": num_params,
            "train_tokens": len(train_data),
            "val_tokens": len(val_data),
            **{k: v for k, v in cfg_exp.items() if k != "checkpoint"},
        }
        mlflow.log_params(hiperparams_log)

        history = []
        best_val_loss = float("inf")
        best_state_dict = None
        inicio = time.time()

        for step in range(max_steps):
            X, Y = get_batch(train_data, T, batch_size, device)
            logits = model(X)
            loss = loss_fn(logits.reshape(-1, vocab_size), Y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 500 == 0 or step == max_steps - 1:
                metricas = estimar_metricas(
                    model, train_data, val_data, T, batch_size, vocab_size, loss_fn, device
                )
                registro = {"step": step, **metricas}
                history.append(registro)

                # Envia as métricas deste step para o gráfico temporal do MLflow
                mlflow.log_metrics(
                    {
                        "train_loss": metricas["train_loss"],
                        "val_loss": metricas["val_loss"],
                        "train_ppl": metricas["train_ppl"],
                        "val_ppl": metricas["val_ppl"],
                    },
                    step=step,
                )

                marcador = ""
                if metricas["val_loss"] < best_val_loss:
                    best_val_loss = metricas["val_loss"]
                    best_state_dict = copy.deepcopy(model.state_dict())
                    marcador = "  [melhor val_loss]"

                print(
                    f"step {step:4d} | "
                    f"train_loss: {metricas['train_loss']:.4f} | "
                    f"val_loss: {metricas['val_loss']:.4f} | "
                    f"val_ppl: {metricas['val_ppl']:6.2f}{marcador}"
                )

        duracao = time.time() - inicio
        best_val_ppl = math.exp(min(best_val_loss, 20.0))

        torch.save(
            {
                "experimento": nome_exp,
                "mlflow_run_id": run.info.run_id,
                "config": {**cfg_exp, "vocab_size": vocab_size},
                "num_params": num_params,
                "best_val_loss": best_val_loss,
                "best_val_ppl": best_val_ppl,
                "train_time_sec": round(duracao, 2),
                "model_state_dict": best_state_dict,
                "history": history,
            },
            ckpt_path,
        )

        # Registra métricas consolidadas e salva o checkpoint .pt + params.yaml como artefatos no MLflow
        mlflow.log_metrics(
            {
                "best_val_loss": best_val_loss,
                "best_val_ppl": best_val_ppl,
                "train_time_sec": round(duracao, 2),
            }
        )
        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(RAIZ / "params.yaml"), artifact_path="config")

        print(
            f"Concluído em {duracao:.1f}s | Melhor val_loss: {best_val_loss:.4f} | "
            f"MLflow Run ID: {run.info.run_id}"
        )
        print(f"Checkpoint salvo em: {ckpt_path}")

    return history


def main():
    parser = argparse.ArgumentParser(description="Treina os experimentos da Hipótese H1 com MLflow.")
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Nome de um experimento específico do params.yaml (ex: passo1_baseline). Se omitido, roda todos.",
    )
    args = parser.parse_args()

    with open(RAIZ / "params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    # Configura o MLflow com banco SQLite local e artefatos salvos na pasta mlruns/
    mlruns_dir = RAIZ / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = RAIZ / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")

    exp_nome = "MiniGPT_SMS_Operadora_H1"
    if mlflow.get_experiment_by_name(exp_nome) is None:
        mlflow.create_experiment(exp_nome, artifact_location=mlruns_dir.as_uri())
    mlflow.set_experiment(exp_nome)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de treinamento : {device}")
    print(f"Diretório MLflow tracking  : {mlruns_dir}")

    experimentos = params["experimentos"]
    if args.exp:
        if args.exp not in experimentos:
            raise KeyError(f"Experimento '{args.exp}' não encontrado. Opções: {list(experimentos.keys())}")
        alvos = {args.exp: experimentos[args.exp]}
    else:
        alvos = experimentos

    curvas_path = RAIZ / "reports" / "training_curves.json"
    curvas_path.parent.mkdir(parents=True, exist_ok=True)

    todas_curvas = {}
    if curvas_path.exists():
        with open(curvas_path, "r", encoding="utf-8") as f:
            todas_curvas = json.load(f)

    for nome_exp, cfg_exp in alvos.items():
        todas_curvas[nome_exp] = treinar_experimento(nome_exp, cfg_exp, params, device)

    with open(curvas_path, "w", encoding="utf-8") as f:
        json.dump(todas_curvas, f, ensure_ascii=False, indent=2)

    print(f"\nHistórico completo das curvas salvo em: {curvas_path}")


if __name__ == "__main__":
    main()