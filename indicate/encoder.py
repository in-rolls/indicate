from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Generator


@contextmanager
def _native_lstm_kernel() -> Generator[None]:
    """Run an LSTM on torch's native CPU kernel instead of oneDNN.

    torch 2.16 on Apple Silicon sends CPU LSTMs through oneDNN, which fails on
    a batch of one with gradients off ("could not create a primitive"):
    https://github.com/pytorch/pytorch/issues/210121. The native kernel is what
    torch 2.15 used on these machines. torch.backends.mkldnn.flags() is avoided
    because it also resets oneDNN's TF32 setting and warns on every call.
    """
    enabled = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        yield
    finally:
        torch.backends.mkldnn.enabled = enabled


class Encoder(nn.Module):
    """LSTM encoder: embedding -> LSTM.

    Returns the full output sequence (for attention) and the final
    ``(hidden, cell)`` state used to initialize the decoder.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, enc_units: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, enc_units, batch_first=True)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        emb = self.embedding(x)
        with _native_lstm_kernel():
            outputs, (h, c) = self.lstm(emb)
        return outputs, (h, c)
