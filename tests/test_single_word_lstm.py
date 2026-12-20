"""A batch of one must run; torch 2.16's oneDNN LSTM failed on it on macOS."""

import torch

from indicate.decoder import Decoder
from indicate.encoder import Encoder


def test_batch_of_one_matches_its_row_in_a_batch():
    torch.manual_seed(0)
    encoder = Encoder(vocab_size=40, embedding_dim=8, enc_units=16).eval()
    decoder = Decoder(vocab_size=40, embedding_dim=8, dec_units=16).eval()
    words = torch.randint(1, 40, (3, 9))
    targets = torch.randint(1, 40, (3, 5))
    with torch.no_grad():
        one_out, one_state = encoder(words[:1])
        out, state = encoder(words)
        one_logits, _ = decoder(targets[:1], one_out, one_state)
        logits, _ = decoder(targets, out, state)
    torch.testing.assert_close(one_out, out[:1])
    torch.testing.assert_close(one_logits, logits[:1])


def test_scoring_leaves_torch_backend_flags_alone():
    # The flag is process-wide; toggling it raced with other threads.
    torch.manual_seed(0)
    encoder = Encoder(vocab_size=40, embedding_dim=8, enc_units=16).eval()
    decoder = Decoder(vocab_size=40, embedding_dim=8, dec_units=16).eval()
    seen = []
    for module in (encoder, decoder):
        module.lstm.register_forward_pre_hook(
            lambda *_: seen.append(torch.backends.mkldnn.enabled)
        )
    before = torch.backends.mkldnn.enabled
    with torch.no_grad():
        out, state = encoder(torch.randint(1, 40, (1, 9)))
        decoder(torch.randint(1, 40, (1, 5)), out, state)
    assert len(seen) >= 2
    assert all(flag == before for flag in seen)
    assert torch.backends.mkldnn.enabled == before
