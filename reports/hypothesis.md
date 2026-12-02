# reports/hypothesis.md

## Hipótese H1
Substituir o modelo Bigram (contexto de 1 caractere) pelo MiniGPT com Atenção Causal Multi-Cabeças,
expandir a janela de contexto para o tamanho completo de um SMS (`T = 160` caracteres) com Embeddings
Posicionais e treinar sobre o corpus filtrado (sem códigos 2FA e notas fiscais) reduzirá a
`val_loss` (Cross-Entropy) e a Perplexidade (`PPL = exp(val_loss)`) no conjunto de validação,
além de aumentar a taxa de geração de ofertas válidas (com franquia `GB/MB`, valor `R$` e CTA).

## Métricas de Avaliação (Mesmo Conjunto de Validação)
- **Métrica Primária:** `val_loss` (Cross-Entropy Loss média em `data/processed/val.pt`).
- **Métrica Derivada:** Perplexidade (`PPL = exp(val_loss)`).
- **Métrica de Domínio (Geração):** Percentual de amostras geradas (de 20 prompts) que contêm estrutura válida de promoção (`GB`/`MB` + `R$` + chamada para ação) sem vazamento de código OTP.

## Como Testar
1. **Treinar baseline:** Modelo Bigram (`nn.Embedding(vocab_size, vocab_size)`), que prevê o próximo caractere olhando apenas o caractere imediatamente anterior (`T = 1`).
2. **Treinar MiniGPT básico (contexto curto):** Transformer reduzido (`T = 16`, `L = 1`, `d = 32`, `h = 2`), capaz de aprender apenas palavras isoladas sem enxergar a estrutura inteira do SMS.
3. **Adicionar contexto completo de SMS e dados limpos:** MiniGPT completo (`T = 160`, `L = 3`, `d = 64`, `h = 4`) treinado sobre `dataset_promocoes.txt` (apenas ofertas reais, sem ruído de 2FA/DANFE).
4. **Comparar no MESMO conjunto de validação:** Avaliar os três modelos usando exatamente o mesmo tensor congelado `data/processed/val.pt` e a mesma semente (`torch.manual_seed(42)`).
