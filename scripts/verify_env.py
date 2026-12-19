"""Environment verification script for Automatic Image Caption Generation.

Checks Python version, virtual environment isolation, required dependencies,
PyTorch CUDA availability, GPU specifications, FP16/FP32 GPU tensor operations,
Streamlit availability, and base configuration integrity.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

REQUIRED_MODULES = [
    "torch",
    "torchvision",
    "streamlit",
    "nltk",
    "rouge_score",
    "yaml",
    "PIL",
    "numpy",
    "pandas",
    "matplotlib",
    "tqdm",
    "pytest",
]


def check_python() -> dict[str, Any]:
    """Return Python version and virtual environment status."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    return {
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "in_venv": in_venv,
    }


def check_packages() -> dict[str, str]:
    """Verify required Python packages can be imported and collect versions."""
    versions: dict[str, str] = {}
    missing: list[str] = []

    for mod_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError:
            missing.append(mod_name)

    if missing:
        raise RuntimeError(f"Missing required packages: {', '.join(missing)}")
    return versions


def verify_gpu() -> dict[str, Any]:
    """Verify PyTorch CUDA availability, GPU metadata, and FP32/FP16 tensor ops."""
    import torch

    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_compiled_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
    }

    if not cuda_available:
        return info

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    info["gpu_name"] = props.name
    info["vram_gb"] = round(props.total_memory / (1024**3), 2)

    # FP32 matrix multiplication smoke test on GPU
    a = torch.randn((256, 256), device=device, dtype=torch.float32)
    b = torch.randn((256, 256), device=device, dtype=torch.float32)
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    info["fp32_matmul_shape"] = tuple(c.shape)

    # FP16 autocast smoke test on GPU (matches RTX 2050 mixed-precision setup)
    with torch.amp.autocast("cuda"):
        c_amp = torch.matmul(a, b)
    torch.cuda.synchronize()
    info["amp_matmul_dtype"] = str(c_amp.dtype)
    info["gpu_op_passed"] = bool(torch.isfinite(c).all() and torch.isfinite(c_amp).all())
    return info


def check_config() -> dict[str, Any]:
    """Load and validate configs/base.yaml."""
    import yaml

    if not BASE_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Base config not found at {BASE_CONFIG_PATH}")

    with BASE_CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return {
        "batch_size": config["training"]["batch_size"],
        "freeze_encoder": config["training"]["freeze_encoder"],
        "use_amp": config["hardware"]["use_amp"],
        "num_workers": config["hardware"]["num_workers"],
    }


def main() -> int:
    """Run all environment checks and print a concise summary."""
    print("=== Automatic Image Caption Generation: Environment Verification ===")
    py_info = check_python()
    print(f"Python Version : {py_info['python_version']}")
    print(f"Executable     : {py_info['executable']}")
    print(f"In Virtual Env : {py_info['in_venv']}")

    pkg_versions = check_packages()
    print("\nInstalled Packages:")
    for name, ver in pkg_versions.items():
        print(f"  - {name}: {ver}")

    gpu_info = verify_gpu()
    print("\nPyTorch & GPU Status:")
    for key, val in gpu_info.items():
        print(f"  - {key}: {val}")

    cfg_info = check_config()
    print("\nBase Config (RTX 2050 Defaults):")
    for key, val in cfg_info.items():
        print(f"  - {key}: {val}")

    if not gpu_info.get("cuda_available") or not gpu_info.get("gpu_op_passed"):
        print("\n[FAIL] CUDA GPU verification failed.")
        return 1

    print("\n[PASS] Environment verification succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
