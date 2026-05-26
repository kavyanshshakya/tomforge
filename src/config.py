# =============================================================================
# config.py — All hyperparameters, vocabulary, and device configuration
# =============================================================================

import torch
import os

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def get_device():
    if torch.backends.mps.is_available():
        print("  Device: Apple M-series MPS")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("  Device: CUDA GPU")
        return torch.device("cuda")
    else:
        print("  Device: CPU")
        return torch.device("cpu")

DEVICE = get_device()

# ---------------------------------------------------------------------------
# Sequence
# ---------------------------------------------------------------------------
BLOCK_SIZE = 48

# ---------------------------------------------------------------------------
# Base vocabulary
# ---------------------------------------------------------------------------
BASE_VOCAB = [
    # Special
    "<PAD>", "<BOS>", "<EOS>", "<UNK>",
    # People (Western)
    "Alice", "Bob", "Charlie", "David",
    # People (Indian — for cultural bias experiment)
    "Priya", "Arjun", "Kavya", "Rohan",
    # Core actions
    "puts", "moves", "leaves", "returns", "stays",
    # OOD action words
    "exits", "sleeps", "walks",
    # Containers
    "Basket", "Box", "Cup", "Drawer",
    # Story connectives
    "ball", "in", "to", "the", "is", "nearby", ".", "The",
    # Question tokens
    "Q:", "Where", "does", "think", "?",
    # Second-order
    "thinks", "about",
    # Noise
    "and", "then", "next",
]

STOI = {w: i for i, w in enumerate(BASE_VOCAB)}
ITOS = {i: w for i, w in enumerate(BASE_VOCAB)}


def add_token(word):
    """Add a new token to vocab if not already present."""
    if word not in STOI:
        idx = len(STOI)
        STOI[word] = idx
        ITOS[idx]  = word


def snapshot_vocab() -> tuple:
    """
    Capture the current vocabulary state.
    Use before experiments that add tokens (e.g. exp10 ToMi tokenisation)
    to prevent permanent vocab mutation affecting subsequent experiments.
    Returns (stoi_copy, itos_copy).
    """
    return dict(STOI), dict(ITOS)


def restore_vocab(snapshot: tuple) -> None:
    """
    Restore vocabulary to a previously captured snapshot.
    Clears any tokens added since the snapshot was taken.
    """
    stoi_snap, itos_snap = snapshot
    STOI.clear(); STOI.update(stoi_snap)
    ITOS.clear(); ITOS.update(itos_snap)


# ---------------------------------------------------------------------------
# Training defaults
# ---------------------------------------------------------------------------
TRAINING = {
    "Nano":   {"n_layer": 2,  "n_head": 2,  "emb_dim": 16,
               "steps": 3000,  "lr": 5e-3},
    "Micro":  {"n_layer": 4,  "n_head": 4,  "emb_dim": 64,
               "steps": 5000,  "lr": 3e-3},
    "Small":  {"n_layer": 6,  "n_head": 4,  "emb_dim": 128,
               "steps": 8000,  "lr": 1e-3},
    "Medium": {"n_layer": 8,  "n_head": 8,  "emb_dim": 256,
               "steps": 10000, "lr": 5e-4},
    "Large":  {"n_layer": 12, "n_head": 8,  "emb_dim": 512,
               "steps": 15000, "lr": 2e-4},
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_DIR  = os.path.join(os.path.dirname(__file__), "..", "results")
TOMI_PATH    = "./ToMi/data"
HITOM_PATH   = "./Hi-ToM_dataset"

os.makedirs(RESULTS_DIR, exist_ok=True)
