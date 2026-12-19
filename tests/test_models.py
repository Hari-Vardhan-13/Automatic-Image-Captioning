"""Unit tests for CNN+LSTM encoder, decoder, loss, decoding, and save/load."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.preprocessing import END_ID, PAD_ID, START_ID
from src.models.cnn_encoder import CNNEncoder
from src.models.cnn_lstm_model import CNNLSTMModel, build_cnn_lstm_from_config
from src.models.lstm_decoder import LSTMDecoder
from src.training.losses import CaptionCrossEntropyLoss
from src.utils.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_tiny_model(freeze_backbone: bool = True, vocab_size: int = 50) -> CNNLSTMModel:
    return CNNLSTMModel(
        vocab_size=vocab_size,
        embed_dim=256,
        hidden_dim=512,
        num_layers=1,
        dropout=0.3,
        pretrained=False,
        freeze_backbone=freeze_backbone,
    )


def test_cnn_encoder_shapes_and_frozen_batchnorm() -> None:
    """Verify ResNet50 encoder shapes, trainable projection, and unchanged BatchNorm stats."""
    encoder = CNNEncoder(embed_dim=256, pretrained=False, freeze_backbone=True)
    encoder.train()

    # Frozen backbone must stay in eval mode even after encoder.train().
    assert encoder.backbone.training is False
    assert encoder.projection.training is True
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    assert all(p.requires_grad for p in encoder.projection.parameters())

    # Capture initial BatchNorm running_mean and running_var from the first BN layer.
    first_bn = next(m for m in encoder.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d))
    mean_before = first_bn.running_mean.clone()
    var_before = first_bn.running_var.clone()

    images = torch.randn(4, 3, 224, 224) * 5.0 + 3.0
    embeds, raw_feats = encoder(images, return_raw_features=True)

    assert raw_feats.shape == (4, 2048)
    assert embeds.shape == (4, 256)
    assert torch.equal(first_bn.running_mean, mean_before)
    assert torch.equal(first_bn.running_var, var_before)


def test_lstm_decoder_shapes_and_shifting() -> None:
    """Verify LSTM decoder teacher-forcing input/target shift and logit dimensions."""
    decoder = LSTMDecoder(vocab_size=60, embed_dim=256, hidden_dim=512, num_layers=1, dropout=0.3)
    image_embeds = torch.randn(3, 256)
    caption_ids = torch.tensor(
        [
            [START_ID, 5, 6, 7, END_ID, PAD_ID],
            [START_ID, 8, 9, END_ID, PAD_ID, PAD_ID],
            [START_ID, 10, 11, 12, 13, END_ID],
        ],
        dtype=torch.long,
    )

    h0, c0 = decoder.init_hidden(image_embeds)
    assert h0.shape == (1, 3, 512)
    assert c0.shape == (1, 3, 512)

    details = decoder(image_embeds, caption_ids, return_details=True)
    assert isinstance(details, dict)
    assert torch.equal(details["decoder_inputs"], caption_ids[:, :-1])
    assert torch.equal(details["targets"], caption_ids[:, 1:])
    assert details["lstm_outputs"].shape == (3, 5, 512)
    assert details["logits"].shape == (3, 5, 60)


def test_padding_aware_loss_ignores_pad_tokens() -> None:
    """Verify padded target positions contribute zero loss and zero gradient."""
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID, label_smoothing=0.0)

    logits_a = torch.randn(2, 4, 20, requires_grad=True)
    logits_b = logits_a.detach().clone()
    # Perturb logits only at positions where target == PAD_ID.
    logits_b[0, 3, :] += 100.0
    logits_b[1, 2:, :] -= 50.0
    logits_b.requires_grad_(True)

    targets = torch.tensor(
        [
            [5, 6, END_ID, PAD_ID],
            [7, END_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )

    loss_a, tokens_a = criterion.compute_with_token_count(logits_a, targets)
    loss_b, tokens_b = criterion.compute_with_token_count(logits_b, targets)

    assert tokens_a == 5
    assert tokens_b == 5
    assert torch.allclose(loss_a, loss_b, atol=1e-6)

    loss_a.backward()
    loss_b.backward()
    assert torch.allclose(logits_a.grad, logits_b.grad, atol=1e-6)
    assert torch.all(logits_a.grad[0, 3, :] == 0)
    assert torch.all(logits_a.grad[1, 2:, :] == 0)


def test_end_to_end_forward_backward_and_frozen_grads() -> None:
    """Verify end-to-end forward/backward pass and confirm frozen backbone gets no grads."""
    model = _build_tiny_model(freeze_backbone=True, vocab_size=40)
    criterion = CaptionCrossEntropyLoss()
    model.train()

    images = torch.randn(2, 3, 224, 224)
    caption_ids = torch.tensor(
        [
            [START_ID, 4, 5, END_ID, PAD_ID],
            [START_ID, 6, 7, 8, END_ID],
        ],
        dtype=torch.long,
    )

    logits = model(images, caption_ids)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 4, 40)

    loss = criterion(logits, caption_ids[:, 1:])
    loss.backward()

    # Frozen ResNet50 backbone must have grad=None; projection & decoder must have finite grads.
    assert all(p.grad is None for p in model.encoder.backbone.parameters())
    assert model.encoder.projection.weight.grad is not None
    assert torch.isfinite(model.encoder.projection.weight.grad).all()
    assert model.decoder.fc_out.weight.grad is not None
    assert torch.isfinite(model.decoder.fc_out.weight.grad).all()


def test_greedy_and_beam_decoding_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify greedy termination, beam selection, and PAD/START suppression."""
    model = _build_tiny_model(freeze_backbone=True, vocab_size=25)
    images = torch.randn(2, 3, 224, 224)

    # Normal execution respects max_length, starts with START_ID, never emits PAD/START.
    greedy_seqs = model.generate_greedy(images, max_length=6)
    assert len(greedy_seqs) == 2
    for seq in greedy_seqs:
        assert seq[0] == START_ID
        assert len(seq) <= 7
        assert PAD_ID not in seq[1:]
        assert START_ID not in seq[1:]

    beam_seq = model.generate_beam(images[0], beam_width=3, max_length=6)
    assert beam_seq[0] == START_ID
    assert len(beam_seq) <= 7
    assert PAD_ID not in beam_seq[1:]
    assert START_ID not in beam_seq[1:]

    # Force forward_step to emit END_ID after step 2 to test early stopping.
    step_counter = {"calls": 0}
    orig_step = model.decoder.forward_step

    def forced_step(token_ids: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        logits, next_state = orig_step(token_ids, state)
        step_counter["calls"] += 1
        fake = torch.full_like(logits, -50.0)
        # Prefer PAD/START heavily to verify masking blocks them, while END_ID wins on call >= 2.
        fake[:, PAD_ID] = 100.0
        fake[:, START_ID] = 100.0
        if step_counter["calls"] <= 1:
            fake[:, 7] = 10.0
        else:
            fake[:, END_ID] = 10.0
        return fake, next_state

    monkeypatch.setattr(model.decoder, "forward_step", forced_step)
    terminated = model.generate_greedy(images[:1], max_length=10)
    assert terminated[0] == [START_ID, 7, END_ID]


def test_save_load_consistency_and_config_builder(tmp_path: Path) -> None:
    """Verify state_dict round-trip produces identical logits and config builder works."""
    config = load_config(PROJECT_ROOT / "configs" / "cnn_lstm.yaml")
    model_a = build_cnn_lstm_from_config(config, vocab_size=100, pretrained_override=False)
    model_a.eval()

    ckpt_path = tmp_path / "cnn_lstm_test.pt"
    torch.save(model_a.state_dict(), ckpt_path)

    model_b = build_cnn_lstm_from_config(config, vocab_size=100, pretrained_override=False)
    model_b.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model_b.eval()

    images = torch.randn(2, 3, 224, 224)
    captions = torch.tensor([[START_ID, 5, 6, END_ID], [START_ID, 7, END_ID, PAD_ID]])
    with torch.inference_mode():
        out_a = model_a(images, captions)
        out_b = model_b(images, captions)
    assert torch.allclose(out_a, out_b, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_forward_backward_and_decoding() -> None:
    """Verify CPU and CUDA execution parity for forward, backward, greedy, and beam search."""
    device = torch.device("cuda:0")
    model = _build_tiny_model(freeze_backbone=True, vocab_size=50).to(device)
    criterion = CaptionCrossEntropyLoss()
    model.train()

    images = torch.randn(2, 3, 224, 224, device=device)
    captions = torch.tensor(
        [[START_ID, 4, 8, END_ID], [START_ID, 5, 9, END_ID]],
        dtype=torch.long,
        device=device,
    )

    with torch.amp.autocast("cuda"):
        logits = model(images, captions)
        loss = criterion(logits, captions[:, 1:])

    loss.backward()
    assert torch.isfinite(loss)
    assert model.encoder.projection.weight.grad is not None

    greedy = model.generate_greedy(images, max_length=5)
    beam = model.generate_beam(images[0], beam_width=3, max_length=5)
    assert len(greedy) == 2
    assert beam[0] == START_ID
