"""Phase 1 environment and configuration verification tests."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch
import torchvision
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_python_version_311() -> None:
    """Ensure the project runs under Python 3.11."""
    assert sys.version_info[:2] == (3, 11)


def test_core_dependencies_importable() -> None:
    """Ensure required ML, evaluation, and UI packages are installed."""
    for module_name in ("torch", "torchvision", "streamlit", "nltk", "rouge_score", "yaml", "PIL"):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_cuda_available_and_gpu_tensor_ops() -> None:
    """Verify CUDA GPU availability and basic FP32/AMP tensor operations."""
    assert torch.cuda.is_available(), "CUDA must be available on the RTX 2050 system."
    device = torch.device("cuda:0")
    x = torch.randn((64, 64), device=device)
    y = torch.randn((64, 64), device=device)
    z = torch.matmul(x, y)
    assert z.device.type == "cuda"
    assert z.shape == (64, 64)
    assert torch.isfinite(z).all()

    with torch.amp.autocast("cuda"):
        z_amp = torch.matmul(x, y)
    assert z_amp.dtype == torch.float16
    assert torch.isfinite(z_amp).all()


def test_torchvision_available() -> None:
    """Verify torchvision is aligned with PyTorch and exposes expected models."""
    assert hasattr(torchvision.models, "resnet50")
    assert hasattr(torchvision.models, "vit_b_16")


def test_base_config_defaults() -> None:
    """Verify RTX 2050 memory-safe defaults exist in configs/base.yaml."""
    config_path = PROJECT_ROOT / "configs" / "base.yaml"
    assert config_path.exists()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["hardware"]["use_amp"] is True
    assert cfg["hardware"]["num_workers"] == 0
    assert cfg["training"]["batch_size"] in (8, 16)
    assert cfg["training"]["freeze_encoder"] is True
