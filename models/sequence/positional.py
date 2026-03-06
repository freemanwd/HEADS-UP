"""
Positional encoding for slice ordering in the sequence model.
"""

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017).

    Provides position information to the sequence model so it can
    distinguish slice ordering within a CT study.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length.
    """

    def __init__(self, d_model: int = 128, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, seq_len: int) -> torch.Tensor:
        """Get positional encoding for given sequence length.

        Args:
            seq_len: Number of positions.

        Returns:
            Positional encoding tensor (1, seq_len, d_model).
        """
        return self.pe[:, :seq_len, :]


class LearnedPositionalEncoding(nn.Module):
    """Learned positional encoding.

    Args:
        d_model: Embedding dimension.
        max_len: Maximum sequence length.
    """

    def __init__(self, d_model: int = 128, max_len: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, seq_len: int) -> torch.Tensor:
        positions = torch.arange(seq_len, device=self.embedding.weight.device)
        return self.embedding(positions).unsqueeze(0)
