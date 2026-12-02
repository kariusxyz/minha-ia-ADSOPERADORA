# MiniGPT-SMS (`minha-ia-ADSOPERADORA`)

**Gerador Autorregressivo de Mensagens Promocionais de Telecomunicações em Nível de Caractere**

Este repositório contém a implementação completa, reprodutível e conteinerizada de um modelo de linguagem **Transformer Decoder-only (MiniGPT)** treinado do zero em PyTorch para redação assistida de mensagens SMS promocionais de operadoras de telefonia, respeitando o limite técnico de **160 caracteres** do protocolo padrão de SMS.

---

## 1. Definição do Problema e Caso de Uso

Equipes de marketing e atendimento em telecomunicações precisam redigir campanhas curtas de SMS contendo gatilhos comerciais, franquia de dados (`GB`/`MB`), valores monetários (`R$`), prazos de validade e chamadas para ação (CTAs), mantendo-se estritamente dentro da janela de **160 caracteres** (padrão GSM-7) para evitar fragmentação e custos extras de disparo.

O **MiniGPT-SMS** atua como uma ferramenta de redação assistida: a partir de uma palavra-chave inicial (ex.: `"OFERTA"`, `"Aproveite"`, `"10GB"`), o modelo gera propostas inéditas caractere por caractere, acompanhadas de telemetria operacional (comprimento exato, validação do teto de 160 caracteres, latência e caracteres ignorados).

---

## 2. Estrutura do Repositório

```text
minha-ia-ADSOPERADORA/
├── data/
│   ├── raw/                  # SMS brutos extraídos localmente (rastreado via DVC, fora do Git)
│   ├── raw.dvc               # Ponteiro criptográfico (hash MD5) dos dados brutos
│   └── processed/            # dataset_promocoes.txt, vocab.json, train.pt e val.pt
├── models/                   # Checkpoints treinados (baseline_bigram.pt, minigpt_curto.pt, minigpt_completo.pt)
├── reports/
│   ├── figures/              # Gráfico comparativo de val_loss (comparacao_val_loss_h1.png)
│   ├── metrics/              # Métricas consolidadas em JSON (eval_h1.json)
│   ├── results_h1.md         # Relatório quantitativo da Hipótese H1
│   └── training_curves.json  # Histórico de perdas e perplexidade por step
├── src/
│   ├── api/
│   │   └── main.py           # API FastAPI com contratos Pydantic, lifespan warm-up e CORS
│   ├── data/
│   │   └── build_dataset.py  # Filtragem ética, tokenização por caractere e split 90/10
│   ├── evaluation/
│   │   ├── evaluate.py       # Avaliação determinística em val.pt e teste em 20 prompts fixos
│   │   └── plot_curves.py    # Geração das curvas de aprendizado
│   ├── models/
│   │   ├── baseline.py       # Modelo de referência Bigram (T = 1)
│   │   ├── inference.py      # Função previsível predict() com @torch.inference_mode()
│   │   └── minigpt.py        # Arquitetura Transformer Decoder-only (MiniGPT)
│   └── training/
│       └── train.py          # Loop de treinamento com AdamW, CrossEntropyLoss e MLflow
├── tests/
│   └── test_model.py         # Suíte de testes unitários e de integração com pytest
├── Dockerfile                # Empacotamento de produção (PyTorch CPU, usuário não-root, HEALTHCHECK)
├── .dockerignore             # Exclusão de dados sensíveis e artefatos de desenvolvimento
├── dvc.yaml                  # Pipeline reprodutível em 4 estágios
├── params.yaml               # Hiperparâmetros centralizados e semente fixa (seed = 42)
├── requirements-api.txt      # Dependências enxutas de inferência
├── DATASET.md                # Manifesto formal dos dados, esquema, splits e ética
└── README.md                 # Documentação principal e relatório técnico
```

---

## 3. Tokenização e Arquitetura do Modelo

### Tokenização em Nível de Caractere
O corpus limpo (`dataset_promocoes.txt`) é convertido em um alfabeto ordenado de todos os caracteres únicos presentes nas mensagens promocionais (`data/processed/vocab.json`), criando mapeamentos bidirecionais (`stoi` e `itos`). Essa escolha elimina tokens desconhecidos (`<UNK>`) diante de abreviações de operadoras, valores monetários (`R$20`), unidades de dados (`10GB`) e links curtos, mantendo uma matriz de incorporação compacta.

### Arquitetura MiniGPT (`src/models/minigpt.py`)
O modelo implementa um **Transformer Decoder-only** autorregressivo:
* **Incorporações (`Embeddings`):** Soma de `token_embedding` ($|V| \times d$) e `position_embedding` ($T \times d$).
* **Blocos Transformer ($L$ camadas):** Cada bloco contém `LayerNorm` pré-atenção, `MultiHeadAttention` com máscara causal triangular inferior (`torch.tril`) impedindo acesso a tokens futuros, conexões residuais, `Dropout(0.15)` e rede densa `FeedForward` ($d \to 4d \to d$) com ativação `GELU`.
* **Cabeça de Linguagem (`lm_head`):** Projeção linear ($d \to |V|$) que produz os *logits* do próximo caractere.
* **Função de Perda:** `nn.CrossEntropyLoss()`, equivalente à maximização da verossimilhança da sequência real de caracteres. Diminuir a `loss` significa concentrar probabilidade no caractere correto e reduzir a **Perplexidade** ($\text{PPL} = \exp(\mathcal{L})$), que representa o número médio de caracteres candidatos plausíveis por posição.

---

## 4. Experimentos (Hipótese H1) e Rastreamento no MLflow

Para testar a **Hipótese H1** (de que enxergar a janela completa de um SMS de 160 caracteres com atenção causal supera modelos de contexto curto na coerência estrutural das ofertas), três execuções progressivas foram registradas no **MLflow** (`sqlite:///mlflow.db` + artefatos em `mlruns/`) sob o experimento `MiniGPT_SMS_Operadora_H1`, mantendo constantes `seed = 42`, `batch_size = 32`, `max_steps = 2500` e os mesmos tensores congelados:

| Run no MLflow | Arquitetura | Contexto ($T$) | Dimensão ($d$) | Blocos ($L$) | Cabeças ($h$) | `lr` | Hipótese Testada |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`passo1_baseline`** | `BigramLanguageModel` | `1` | — | `0` | `0` | `0.01` | **Controle Estatístico:** piso de desempenho baseado apenas na transição entre pares consecutivos de caracteres. |
| **`passo2_minigpt_basico`** | `MiniGPT` | `16` | `32` | `1` | `2` | `0.001` | **H1a (Atenção Local):** impacto da atenção causal e posição em janelas curtas de 2 a 3 palavras. |
| **`passo3_minigpt_completo`** | `MiniGPT` | `160` | `64` | `3` | `4` | `0.0003` | **H1b (Contexto Global SMS):** conexão de longo alcance entre gatilho, franquia, preço e CTA na janela integral de 160 caracteres. |

* **Checkpoint Selecionado (`models/minigpt_completo.pt`):** Salvo automaticamente pelo critério *Best Validation Checkpoint* (menor `val_loss` avaliada a cada 500 passos sobre `val.pt`), armazenando `model_state_dict`, `config`, `best_val_loss`, `best_val_ppl` e o `mlflow_run_id`.
* **Diagnóstico de Ajuste:**
  * *Underfitting:* Observado em `passo1_baseline` ($T=1$) e `passo2_minigpt_basico` ($T=16$), onde `train_loss` e `val_loss` estagnam precocemente devido à incapacidade de relacionar início e fim da oferta.
  * *Overfitting:* Sinais moderados observados nas iterações finais de `passo3_minigpt_completo` (~170 mil parâmetros treinados sobre um volume restrito de SMS de um único aparelho), mitigados por `Dropout(0.15)`, seleção antecipada do checkpoint de menor `val_loss` e penalidade de repetição na decodificação.

---

## 5. Métricas, Análise de Erros, Ética e Limitações

### Métricas de Validação e Teste Reservado
1. **Cross-Entropy Loss (`val_loss`) e Perplexidade (`val_ppl`):** Calculadas deterministicamente sobre 100% das janelas contíguas de `val.pt`.
2. **Taxa de Ofertas Válidas (%):** Avaliada sobre 20 *prompts* fixos reservados (`evaluate.py`), exigindo presença de ao menos 2 de 3 elementos estruturais (`GB`/`MB`, `R$`, CTA) e 0 vazamentos de termos privados (`PIN`/`2FA`).
3. **Aderência ao Canal SMS e Latência:** Verificação de comprimento $\le 160$ caracteres e tempo de resposta em milissegundos.

### Análise de Erro Real e o que ele Revela
Durante os testes com o prefixo fora da distribuição `"MATEUS"` e temperatura baixa (`0.30`) antes dos ajustes de decodificação, o modelo gerou:
> `"MATEUS Claro controle com com dito para de R$20 no seu presticia e ganhe ate 10GB de bonus por 7 dias dias. Aproveite Responda 31o dias clula e con"`

Esse caso revela quatro características estruturais:
1. **Sensibilidade a prefixos fora da distribuição (*OOD*):** Nomes próprios raramente iniciam SMS de operadoras, deslocando os vetores iniciais de atenção.
2. **Fusão lexical em nível de caractere (`"presticia"`, `"clula"`):** A rede acerta entidades frequentes (`"Claro controle"`, `"R$20"`, `"10GB"`), mas combina sílabas de palavras distintas do treino devido ao tamanho limitado do corpus.
3. **Loops locais (`"com com"`, `"dias dias"`):** Temperaturas baixas sem penalidade de repetição favorecem ciclos curtos, corrigidos pela introdução de `repetition_penalty = 1.15` e filtro `top_k = 12`.
4. **Emenda entre ofertas (`"...7 dias dias. Aproveite..."`):** A ausência de delimitadores explícitos de fim de SMS faz o modelo iniciar uma nova oferta após o ponto final até atingir o limite de tokens.

### Ética, Privacidade e Transparência
* **Proteção de Dados Pessoais:** Os SMS brutos foram coletados localmente sem *root* em dispositivo próprio e nunca são enviados ao GitHub (bloqueados via `.gitignore` e `.dockerignore`).
* **Sanitização na Entrada:** O script `build_dataset.py` descarta automaticamente mensagens contendo códigos de verificação (`PIN`, `2FA`, tokens bancários) e informações sensíveis antes de gerar o dataset de treino.
* **Transparência na Interface e API:** O sistema não finge ser um canal oficial de atendimento nem garante validade comercial das ofertas geradas. A API expõe explicitamente o modo de decodificação, o limite de 160 caracteres e os caracteres ignorados fora do vocabulário.

---

## 6. Como Reproduzir e Executar

### 6.1. Instalação e Reprodução de Dados/Modelo via DVC
```bash
git clone <URL_DO_REPOSITORIO> minha-ia-ADSOPERADORA
cd minha-ia-ADSOPERADORA
python3 -m venv .venv
source .venv/bin/activate
pip install torch pyyaml fastapi uvicorn pydantic mlflow dvc pytest matplotlib

# Baixa os dados congelados e o checkpoint vencedor (models/minigpt_completo.pt)
dvc pull

# (Opcional) Reexecuta todo o pipeline reprodutível do zero
dvc repro
```

### 6.2. Visualizar Experimentos no MLflow
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
# Acesse: http://127.0.0.1:5001
```

### 6.3. Executar Testes Automatizados (`pytest`)
```bash
python3 -m pytest -v
```

### 6.4. Subir a API FastAPI Localmente
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
# Documentação interativa Swagger UI: http://127.0.0.1:8000/docs
```

**Exemplo de chamada (`POST /api/v1/gerar`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/gerar \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Aproveite", "temperature": 0.65, "seed": 42}'
```

### 6.5. Deploy Empacotado com Docker
```bash
docker build -t minigpt-sms-api:1.0.0 .
docker run -d --name minigpt-sms-container -p 8000:8000 --restart unless-stopped minigpt-sms-api:1.0.0

# Verificação de saúde do contêiner
curl -s http://127.0.0.1:8000/health
```