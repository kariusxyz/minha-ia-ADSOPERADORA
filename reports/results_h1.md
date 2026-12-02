# Relatório de Avaliação — Hipótese H1 (`results_h1.md`)

## 1. Veredito da Hipótese H1
- **Status:** CONFIRMADA
- **Ganho sobre o Baseline Bigram:** redução de **42.88%** na `val_loss` (`2.5018` para `1.4291`) e redução de **65.85%** na Perplexidade (`12.21` para `4.17`).
- **Conjunto de Validação:** avaliado de forma determinística sobre `data/processed/val.pt`.

## 2. Tabela Comparativa dos Experimentos

| Experimento | Arquitetura | Contexto (`T`) | Parâmetros | `val_loss` | Perplexidade (`PPL`) | Ofertas Válidas (%) | Tempo Treino (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `passo1_baseline` | Baseline Bigram | 160 | 7,569 | **2.5018** | **12.21** | 50.0% | 5.5s |
| `passo2_minigpt_basico` | MiniGPT Curto (L=1, d=32, h=2) | 16 | 18,839 | **2.3105** | **10.08** | 45.0% | 11.5s |
| `passo3_minigpt_completo` | MiniGPT Completo (L=3, d=64, h=4) | 160 | 170,967 | **1.4291** | **4.17** | 75.0% | 191.1s |

## 3. Comparação Qualitativa das Promoções Geradas (`temperature = 0.75`)

### Baseline Bigram (`passo1_baseline`)
1. **[VÁLIDA]** `OFERTA c IMime Re conuderareme cita go sess:///co. pr pr eme ITutaimoleres dom fomoveme 5GB anaraitir CO onober,020 us Cl! a cam aia be q`
2. **[INCOMPLETA]** `Aproveite 5.`
3. **[VÁLIDA]** `Recarregue CLAp PP clive ce 10 prostaitrose costo htar a poue 10GAcu + bare tela de diras AIGB tese daltagua dora R$34,9/ ha de bo e am 190GB`

### MiniGPT Curto (L=1, d=32, h=2) (`passo2_minigpt_basico`)
1. **[VÁLIDA]** `OFERTA c IMimes Reconude artena ita go sessp///bive paro emerando por por raom fou pareu abranar GB condo dons R$20 ulint! a com aia be q`
2. **[INCOMPLETA]** `Aproveite pra la pou mainude com cotimiar no fains ce NechttpsAATA20 RATAcarestes: sisa APRAprecompp/m/GB etitomralt. AS:/Ap/bes:/claro. Re`
3. **[INCOMPLETA]** `Recarregue paro Pa clarole cefeustay]item e costos///0 po/ces:/t///ubimes.clar a de diras Appecamaredartagua do a dinda Y ha de pote am 190Gu`

### MiniGPT Completo (L=3, d=64, h=4) (`passo3_minigpt_completo`)
1. **[VÁLIDA]** `OFERTA A VODON! Recarregue a partivago de R$20 val. Contus e Int, efo prestao seu R$10,000, anclaisibem hono 10GB de bonus para REZAS R$3`
2. **[VÁLIDA]** `Aproveite 30 dias para inte! Recarregue a partir de R$17 hojeica e agandos para NAC 988 cais dias poras ponticom`
3. **[VÁLIDA]** `Recarregue partes dia val e 10GB pagair R$29,9 dis. 7 dias de valdado abaia! Claro controle e p/ apenas aproveita eclaro esa dias aproveite s`
