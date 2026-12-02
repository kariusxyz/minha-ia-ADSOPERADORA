import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    """
    Baseline autorregressivo de contexto mínimo (T = 1).
    Cada linha i da tabela de embedding armazena diretamente os logits
    do próximo caractere dado o caractere atual i.
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, T_current) -> logits: (B, T_current, vocab_size)
        return self.token_embedding_table(idx)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.75,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits = self(idx)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


if __name__ == "__main__":
    # Teste rápido de dimensões e contagem de parâmetros
    modelo_teste = BigramLanguageModel(vocab_size=80)
    x_dummy = torch.randint(0, 80, (4, 160))
    out = modelo_teste(x_dummy)
    print(f"Bigram OK | Saída: {tuple(out.shape)} | Parâmetros: {sum(p.numel() for p in modelo_teste.parameters()):,}")