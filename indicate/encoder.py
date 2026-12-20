from __future__ import annotations

import torch
from torch import nn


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
        # torch 2.16 on Apple Silicon runs CPU LSTMs through oneDNN, which
        # fails on a batch of one with gradients off ("could not create a
        # primitive"; https://github.com/pytorch/pytorch/issues/210121). Two
        # copies of the row avoid that kernel without touching torch's
        # process-wide backend flags, which other threads share.
        if x.shape[0] == 1:
            outputs, (h, c) = self.forward(torch.cat([x, x]))
            return outputs[:1], (h[:, :1], c[:, :1])
        emb = self.embedding(x)
        outputs, (h, c) = self.lstm(emb)
        return outputs, (h, c)
