# Manifesto do Dataset (`DATASET.md`)

Este documento descreve a origem, governança, esquema técnico, estratégia de particionamento (*splits*), rastreabilidade via DVC e limitações do conjunto de dados utilizado no projeto **`minha-ia-ADSOPERADORA`**.

---

## 1. Identificação e Origem dos Dados

* **Nome do Dataset:** Corpus de SMS Promocionais de Operadora (`dataset_promocoes`).
* **Origem e Coleta:** Mensagens SMS reais recebidas na caixa de entrada de um smartphone Android 12 pessoal, extraídas localmente sem privilégios de superusuário (*root*) por meio da consulta ao `ContentProvider` oficial de SMS do Android (`content://sms/inbox`) utilizando Termux:API / ADB via cabo USB.
* **Idioma:** Português Brasileiro (`pt-BR`).
* **Domínio:** Comunicações comerciais e promocionais de operadoras de telefonia móvel (ofertas de planos controle, pacotes de internet em `GB`/`MB`, recargas premiadas e alertas de vencimento).

---

## 2. Licença, Privacidade e Governança

* **Licença de Uso:** Uso estritamente acadêmico, educacional e privado. Os dados brutos pertencem ao titular do aparelho onde a coleta foi realizada e não possuem licença de redistribuição pública.
* **Isolamento do Repositório Git:** Por conterem comunicações recebidas em dispositivo pessoal, os arquivos brutos (`data/raw/`) e intermediários (`data/processed/dataset_promocoes.txt`, `train.pt`, `val.pt`) são explicitamente bloqueados no `.gitignore` e `.dockerignore`, sendo versionados exclusivamente por meio de ponteiros criptográficos (hashes MD5) no **DVC** (`data/raw.dvc` e `dvc.lock`).
* **Filtragem Ética e Sanitização (`src/data/build_dataset.py`):**
  * Apenas mensagens originadas de remetentes curtos (*shortcodes* de operadora) e contendo vocabulário promocional são mantidas.
  * Mensagens pessoais, notificações bancárias e códigos de autenticação em dois fatores (`PIN`, `2FA`, senhas temporárias) são descartados automaticamente durante o pré-processamento para impedir qualquer memorização ou vazamento na geração.

---

## 3. Esquema dos Artefatos de Dados

O pipeline de preparação (`src/data/build_dataset.py`) transforma o arquivo bruto em quatro artefatos padronizados dentro de `data/processed/`:

| Arquivo | Formato | Esquema / Estrutura Interna | Papel no Pipeline |
| :--- | :--- | :--- | :--- |
| `data/raw/sms_recebidos.md` | Markdown / Texto | Registros brutos extraídos da caixa de entrada do Android 12. | Entrada primária rastreada por `data/raw.dvc`. |
| `data/processed/dataset_promocoes.txt` | Texto UTF-8 | Uma mensagem promocional limpa por linha (`\n`), preservando caixa alta/baixa, pontuação e símbolos (`R$`, `%`, `:`). | Corpus textual filtrado após remoção de ruído e `2FA`. |
| `data/processed/vocab.json` | JSON | `{"vocab_size": int, "stoi": {char: int}, "itos": {"int": char}}` | Vocabulário fechado em nível de caractere compartilhado entre treino, avaliação e API. |
| `data/processed/train.pt` | Tensor PyTorch (`torch.int64`) | Vetor unidimensional 1D contendo a sequência contínua de índices dos SMS de treinamento. | Alimenta a amostragem de lotes `(B, T)` no `train.py`. |
| `data/processed/val.pt` | Tensor PyTorch (`torch.int64`) | Vetor unidimensional 1D contendo a sequência contínua de índices dos SMS de validação. | Avaliação congelada de `val_loss` e `val_ppl`. |

---

## 4. Estratégia de Particionamento (*Splits*) e Reprodutibilidade

* **Unidade de Divisão:** O particionamento é realizado **por mensagem completa** (linha inteira do corpus filtrado) *antes* da concatenação em tensores 1D, evitando que uma mesma promoção seja cortada ao meio e apareça simultaneamente no treino e na validação (*data leakage*).
* **Proporção:** **90%** para treinamento (`train.pt`) e **10%** para validação (`val.pt`), definida em `params.yaml` (`split_ratio: 0.9`).
* **Determinismo:** O embaralhamento pré-divisão utiliza gerador pseudoaleatório travado com **`seed = 42`**, assegurando que qualquer execução de `dvc repro` produza exatamente os mesmos tensores e o mesmo `vocab.json`.
* **Janelas de Leitura:** Durante o treinamento e validação, os tensores são fatiados em pares $(X, Y)$ de comprimento $T = 160$ tokens deslocados em 1 caractere ($Y_t = X_{t+1}$).

---

## 5. Limitações Conhecidas do Dataset

1. **Volume Restrito e Viés de Fonte Única:** Como os SMS provêm da caixa de entrada de um único aparelho e operadora predominante, o vocabulário e os padrões de oferta refletem o estilo específico dessa operadora, limitando a diversidade lexical e favorecendo *overfitting* em modelos de alta capacidade.
2. **Vocabulário Fechado em Nível de Caractere:** Símbolos, emojis ou caracteres especiais ausentes em `dataset_promocoes.txt` não existem em `vocab.json` e são filtrados durante a inferência (`caracteres_ignorados` na API).
3. **Ausência de Tokens Especiais de Delimitação (`<BOS>` / `<EOS>`):** As mensagens no corpus são separadas apenas por quebras de linha simples (`\n`), o que exige interrupção explícita na quebra de linha durante a decodificação para evitar que o modelo emende duas promoções seguidas.
4. **Desbalanceamento de Prefixos:** Palavras-chave típicas de telecomunicações (`"Aproveite"`, `"Claro"`, `"OFERTA"`) possuem alta densidade no início das frases, enquanto nomes próprios ou saudações genéricas representam entradas fora da distribuição (*Out-of-Distribution*).