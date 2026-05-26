# =============================================================================
# models.py — Model architectures
# =============================================================================

import torch
import torch.nn as nn
from src.config import STOI, BLOCK_SIZE


class TinyTransformer(nn.Module):
    """
    Causal transformer for token-level sequence modelling.
    Used at all scales: Nano (12k) through Large (10M).
    """
    def __init__(self, n_layer: int, n_head: int, emb_dim: int):
        super().__init__()
        assert emb_dim % n_head == 0, \
            f"emb_dim ({emb_dim}) must be divisible by n_head ({n_head})"

        self.n_layer   = n_layer
        self.n_head    = n_head
        self.emb_dim   = emb_dim

        self.token_emb = nn.Embedding(len(STOI), emb_dim)
        self.pos_emb   = nn.Embedding(BLOCK_SIZE, emb_dim)

        encoder_layer  = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=n_head,
            dim_feedforward=emb_dim * 4,
            batch_first=True, dropout=0.0, norm_first=True)
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.head   = nn.Linear(emb_dim, len(STOI))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T    = x.shape[1]
        mask = torch.triu(
            torch.ones(T, T, device=x.device) * float("-inf"), diagonal=1)
        tok  = self.token_emb(x)
        pos  = self.pos_emb(torch.arange(T, device=x.device))
        h    = self.blocks(tok + pos, mask=mask)
        return self.head(h)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LSTMBaseline(nn.Module):
    """LSTM baseline — same vocab interface as TinyTransformer."""
    def __init__(self, emb_dim: int = 32, hidden: int = 64, n_layer: int = 2):
        super().__init__()
        self.emb  = nn.Embedding(len(STOI), emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden, n_layer, batch_first=True)
        self.head = nn.Linear(hidden, len(STOI))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.emb(x))
        return self.head(h)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build(scale_name: str) -> TinyTransformer:
    """Build a TinyTransformer from a named scale config."""
    from src.config import TRAINING, STOI, DEVICE
    cfg = TRAINING[scale_name]
    m   = TinyTransformer(cfg["n_layer"], cfg["n_head"], cfg["emb_dim"])
    # Rebuild embeddings in case vocab has grown since initial definition
    m.token_emb = nn.Embedding(len(STOI), cfg["emb_dim"])
    m.head      = nn.Linear(cfg["emb_dim"], len(STOI))
    return m.to(DEVICE)


def print_model_table():
    print(f"\n  {'Model':<20} {'Params':>12}")
    print("  " + "-" * 34)
    for name in ["Nano", "Micro", "Small", "Medium", "Large"]:
        m = build(name)
        print(f"  {name:<20} {m.num_params:>12,}")
    print(f"  {'LSTM_2L':<20} {LSTMBaseline().num_params:>12,}")
