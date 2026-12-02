import json
import random
import re
from pathlib import Path

import torch
import yaml


def limpar_e_filtrar_sms(texto_md: str) -> tuple[list[str], int]:
    blocos = re.split(r"^---\s*$", texto_md, flags=re.MULTILINE)

    palavras_bloqueadas = [
        "nao compartilhe", "não compartilhe", "seu codigo", "seu código",
        "codigo de verificacao", "código de verificação", "token", "digite o pin",
        "atualizar as configuracoes", "atualizar as configurações",
        "atualizacao concluida", "atualização concluída",
        "aparelho esta configurado", "aparelho está configurado",
        "compra aprovada", "pix recebido", "pix enviado", "fatura fechada",
        "danfe", "nfce"
    ]

    palavras_promocao = [
        "oferta", "promo", "bonus", "bônus", "gb", "mb", "gigas",
        "recarga", "recarregue", "plano", "controle", "pre-pago", "pré-pago",
        "pos-pago", "pós-pago", "ilimitado", "ilimitada", "desconto",
        "aproveite", "pacote", "r$", "internet", "whatsapp", "youtube", "flex"
    ]

    mensagens_filtradas = []
    for bloco in blocos:
        limpo = re.sub(r"^#.*$", "", bloco, flags=re.MULTILINE)
        limpo = re.sub(r"^-\s*\*\*Data:\*\*.*$", "", limpo, flags=re.MULTILINE)
        limpo = re.sub(r"^-\s*\*\*Mensagem:\*\*\s*", "", limpo.strip(), flags=re.MULTILINE)
        limpo = " ".join(limpo.split())

        if not limpo:
            continue

        texto_min = limpo.lower()
        if any(termo in texto_min for termo in palavras_bloqueadas):
            continue
        if any(termo in texto_min for termo in palavras_promocao):
            mensagens_filtradas.append(limpo)

    mensagens_unicas = list(dict.fromkeys(mensagens_filtradas))
    return mensagens_unicas, len(blocos)


def main():
    raiz = Path(__file__).resolve().parents[2]
    with open(raiz / "params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    seed = params["seed"]
    split_ratio = params["split_ratio"]
    raw_path = raiz / params["data"]["raw_path"]
    clean_path = raiz / params["data"]["clean_path"]
    vocab_path = raiz / params["data"]["vocab_path"]
    train_tensor_path = raiz / params["data"]["train_tensor"]
    val_tensor_path = raiz / params["data"]["val_tensor"]

    clean_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Arquivo bruto não encontrado em: {raw_path}")

    texto_bruto = raw_path.read_text(encoding="utf-8")
    mensagens, total_blocos = limpar_e_filtrar_sms(texto_bruto)

    if len(mensagens) < 5:
        raise ValueError(
            f"Apenas {len(mensagens)} mensagens promocionais foram encontradas. "
            "Revise os filtros em limpar_e_filtrar_sms()."
        )

    # Embaralha as mensagens completas antes de dividir (evita vazamento entre treino e validação)
    rng = random.Random(seed)
    mensagens_embaralhadas = mensagens.copy()
    rng.shuffle(mensagens_embaralhadas)

    corte = max(1, int(split_ratio * len(mensagens_embaralhadas)))
    train_msgs = mensagens_embaralhadas[:corte]
    val_msgs = mensagens_embaralhadas[corte:]

    # Garante comprimento mínimo para janelas de T=160 sem misturar mensagens de treino na validação
    t_max = params["experimentos"]["passo3_minigpt_completo"]["T"]
    train_text = "\n".join(train_msgs) + "\n"
    val_text = "\n".join(val_msgs) + "\n"

    while len(train_text) <= t_max + 2:
        train_text += "\n".join(train_msgs) + "\n"
    while len(val_text) <= t_max + 2:
        val_text += "\n".join(val_msgs) + "\n"

    # Constrói vocabulário único sobre o corpus limpo completo
    corpus_completo = "\n".join(mensagens) + "\n"
    chars = sorted(list(set(corpus_completo)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {str(i): ch for i, ch in enumerate(chars)}

    encode = lambda s: [stoi[ch] for ch in s]

    train_tensor = torch.tensor(encode(train_text), dtype=torch.long)
    val_tensor = torch.tensor(encode(val_text), dtype=torch.long)

    # Salva artefatos processados
    clean_path.write_text(corpus_completo, encoding="utf-8")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({"vocab_size": len(chars), "stoi": stoi, "itos": itos}, f, ensure_ascii=False, indent=2)

    torch.save(train_tensor, train_tensor_path)
    torch.save(val_tensor, val_tensor_path)

    print("=== RESUMO DO DATASET PROCESSADO (EDA) ===")
    print(f"Blocos analisados no raw : {total_blocos}")
    print(f"SMS promocionais únicos  : {len(mensagens)} (Treino: {len(train_msgs)} | Validação: {len(val_msgs)})")
    print(f"Tamanho do vocabulário   : |V| = {len(chars)} caracteres")
    print(f"Tokens (caracteres)      : Treino = {len(train_tensor)} | Validação = {len(val_tensor)}")
    print(f"Arquivos salvos em       : {clean_path.parent}")
    print("\nAmostra das 3 primeiras promoções limpas:")
    for idx, msg in enumerate(mensagens[:3], start=1):
        print(f"  {idx}. {msg}")


if __name__ == "__main__":
    main()