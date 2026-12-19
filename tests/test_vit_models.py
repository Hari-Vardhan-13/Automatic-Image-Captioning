"""Unit tests for ViT-B/16 encoder, Transformer decoder, causal masking, and ViTCaptioner."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.preprocessing import END_ID, PAD_ID, START_ID
from src.models.transformer_decoder import TransformerCaptionDecoder
from src.models.vit_captioner import ViTCaptioner, build_vit_captioner_from_config
from src.models.vit_encoder import ViTEncoder
from src.training.losses import CaptionCrossEntropyLoss
from src.utils.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_tiny_vit_model(vocab_size: int = 50, freeze_backbone: bool = True) -> ViTCaptioner:
    return ViTCaptioner(
        vocab_size=vocab_size,
        embed_dim=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.3,
        max_len=64,
        pretrained=False,
        freeze_backbone=freeze_backbone,
    )


def test_vit_encoder_patch_shapes_and_frozen_eval() -> None:
    """Verify ViT encoder preserves all 196 patch tokens (no CLS/pooling) and stays in eval."""
    encoder = ViTEncoder(embed_dim=256, pretrained=False, freeze_backbone=True)
    encoder.train()

    assert encoder.backbone.training is False
    assert encoder.projection.training is True
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    assert all(p.requires_grad for p in encoder.projection.parameters())

    images = torch.randn(2, 3, 224, 224)
    projected, raw_feats = encoder(images, return_raw_features=True)
    assert raw_feats.shape == (2, 196, 768)
    assert projected.shape == (2, 196, 256)

    # Confirm frozen backbone produces deterministic outputs even under encoder.train().
    projected_2 = encoder(images)
    assert torch.equal(projected, projected_2)


def test_transformer_decoder_causal_mask_and_cross_attention() -> None:
    """Verify no future-token leakage, padding masks, and visual cross-attention sensitivity."""
    decoder = TransformerCaptionDecoder(
        vocab_size=60,
        d_model=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.0,
    )
    decoder.eval()

    visual_memory = torch.randn(2, 196, 256)
    caption_ids = torch.tensor(
        [
            [START_ID, 5, 12, 18, 22, END_ID, PAD_ID],
            [START_ID, 7, 14, 19, END_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )

    details = decoder(visual_memory, caption_ids, return_details=True)
    assert isinstance(details, dict)
    assert torch.equal(details["decoder_inputs"], caption_ids[:, :-1])
    assert torch.equal(details["targets"], caption_ids[:, 1:])
    assert details["decoder_outputs"].shape == (2, 6, 256)
    assert details["logits"].shape == (2, 6, 60)

    expected_pad_mask = caption_ids[:, :-1] == PAD_ID
    assert torch.equal(details["tgt_key_padding_mask"], expected_pad_mask)
    assert details["causal_mask"].dtype == torch.bool

    # Mutate future token at index 3: outputs at index 0, 1, 2 must remain strictly identical.
    mutated_caps = caption_ids.clone()
    mutated_caps[:, 3] = 44
    with torch.inference_mode():
        logits_base = decoder(visual_memory, caption_ids)
        logits_mut = decoder(visual_memory, mutated_caps)
    assert torch.allclose(logits_base[:, :3, :], logits_mut[:, :3, :], atol=1e-6)
    assert not torch.allclose(logits_base[:, 3:, :], logits_mut[:, 3:, :], atol=1e-6)

    # Mutate visual memory: decoder logits must change via visual cross-attention.
    with torch.inference_mode():
        logits_alt_mem = decoder(torch.zeros_like(visual_memory), caption_ids)
    assert not torch.allclose(logits_base, logits_alt_mem, atol=1e-4)


def test_vit_captioner_forward_backward_and_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify forward/backward grads, feature-path equivalence, greedy, and beam search."""
    model = _build_tiny_vit_model(vocab_size=40, freeze_backbone=True)
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)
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
    assert all(p.grad is None for p in model.encoder.backbone.parameters())
    assert model.encoder.projection.weight.grad is not None
    assert torch.isfinite(model.encoder.projection.weight.grad).all()
    assert model.decoder.fc_out.weight.grad is not None
    assert torch.isfinite(model.decoder.fc_out.weight.grad).all()

    # Eval equivalence between online images and extracted patch features
    model.eval()
    with torch.inference_mode():
        raw_feats = model.encoder.extract_features(images)
        logits_img = model(images, caption_ids)
        logits_feat = model.forward_from_features(raw_feats, caption_ids)
    assert torch.allclose(logits_img, logits_feat, atol=1e-6)

    greedy = model.generate_greedy(images, max_length=6)
    beam = model.generate_beam(images[0], beam_width=3, max_length=6)
    assert len(greedy) == 2
    assert greedy[0][0] == START_ID
    assert beam[0] == START_ID
    assert PAD_ID not in greedy[0][1:] and START_ID not in greedy[0][1:]
    assert PAD_ID not in beam[1:] and START_ID not in beam[1:]

    # Early END_ID termination & PAD/START masking check
    calls = {"n": 0}
    orig_next = model.decoder.next_token_logits

    def forced_next(mem: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        logits_step = orig_next(mem, prefix)
        calls["n"] += 1
        fake = torch.full_like(logits_step, -50.0)
        fake[:, PAD_ID] = 100.0
        fake[:, START_ID] = 100.0
        if calls["n"] == 1:
            fake[:, 9] = 10.0
        else:
            fake[:, END_ID] = 10.0
        return fake

    monkeypatch.setattr(model.decoder, "next_token_logits", forced_next)
    early = model.generate_greedy(images[:1], max_length=10)
    assert early[0] == [START_ID, 9, END_ID]


def test_vit_save_load_consistency_and_config_builder(tmp_path: Path) -> None:
    """Verify state_dict save/load parity and config builder instantiation."""
    cfg = load_config(PROJECT_ROOT / "configs" / "vit_transformer.yaml")
    model_a = build_vit_captioner_from_config(cfg, vocab_size=80, pretrained_override=False)
    model_a.eval()

    ckpt_path = tmp_path / "vit_test.pt"
    torch.save(model_a.state_dict(), ckpt_path)

    model_b = build_vit_captioner_from_config(cfg, vocab_size=80, pretrained_override=False)
    model_b.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model_b.eval()

    images = torch.randn(2, 3, 224, 224)
    captions = torch.tensor([[START_ID, 4, 5, END_ID], [START_ID, 6, END_ID, PAD_ID]])
    with torch.inference_mode():
        out_a = model_a(images, captions)
        out_b = model_b(images, captions)
    assert torch.allclose(out_a, out_b, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_vit_cuda_amp_forward_backward_and_decoding() -> None:
    """Verify CUDA FP16 AMP forward/backward and decoding for ViTCaptioner."""
    device = torch.device("cuda:0")
    model = _build_tiny_vit_model(vocab_size=50, freeze_backbone=True).to(device)
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)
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
