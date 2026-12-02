import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """Cabeça individual de Masked Self-Attention (atenção causal)."""

    def __init__(self, d: int, head_dim: int, T: int):
        super().__init__()
        self.key = nn.Linear(d, head_dim, bias=False)
        self.query = nn.Linear(d, head_dim, bias=False)
        self.value = nn.Linear(d, head_dim, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(T, T)))
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        T_current = x.size(1)
        scores = scores.masked_fill(self.mask[:T_current, :T_current] == 0, float("-inf"))
        A = F.softmax(scores, dim=-1)
        return A @ V


class MultiHeadAttention(nn.Module):
    """Executa h cabeças de atenção em paralelo e projeta a concatenação."""

    def __init__(self, d: int, h: int, T: int):
        super().__init__()
        assert d % h == 0, f"d ({d}) deve ser divisível por h ({h})"
        head_dim = d // h
        self.heads = nn.ModuleList([Head(d, head_dim, T) for _ in range(h)])
        self.projection = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.projection(out)


class FeedForward(nn.Module):
    """Rede densa posição-a-posição com expansão 4x e ativação GELU."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Bloco Decoder-only com Pre-LayerNorm e conexões residuais."""

    def __init__(self, d: int, h: int, T: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attention = MultiHeadAttention(d, h, T)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Modelo de linguagem autorregressivo em nível de caractere."""

    def __init__(self, vocab_size: int, d: int, T: int, L: int, h: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.T = T
        self.L = L
        self.h = h

        self.token_embedding = nn.Embedding(vocab_size, d)
        self.position_embedding = nn.Embedding(T, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, h, T) for _ in range(L)])
        self.ln_final = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T_current = idx.shape
        pos = torch.arange(T_current, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.75,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.T:]
            logits = self(idx_cond)[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx


if __name__ == "__main__":
    # Teste rápido das configurações do Passo 2 (curto) e Passo 3 (completo)
    for nome, cfg in [
        ("Passo 2 (curto)", {"vocab_size": 80, "d": 32, "T": 16, "L": 1, "h": 2}),
        ("Passo 3 (completo)", {"vocab_size": 80, "d": 64, "T": 160, "L": 3, "h": 4}),
    ]:
        m = MiniGPT(**cfg)
        x_dummy = torch.randint(0, 80, (4, cfg["T"]))
        out = m(x_dummy)
        params = sum(p.numel() for p in m.parameters())
        print(f"{nome} OK | Saída: {tuple(out.shape)} | Parâmetros: {params:,}")