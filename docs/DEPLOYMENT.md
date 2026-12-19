# Deployment and Runtime Guide

## 1. Required Inference Artifacts

Place these files relative to the repository root before starting **CaptionVision AI**:

| Artifact | Purpose | Expected Size | Included in Git? |
| :--- | :--- | :---: | :--- |
| `checkpoints/vit_transformer/best_model.pth` | Trained Epoch 26 ViT-Transformer weights + embedded config & vocab fingerprint | `374.22 MB` (`392,397,949` bytes) | No (`> 100 MB` limit; hosted on [GitHub Release v1.0.0](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0)) |
| `data/processed/vocab.json` | `3,478`-token vocabulary mapping (`<pad>=0`, `<start>=1`, `<end>=2`, `<unk>=3`) | `115.6 KB` (`118,385` bytes) | Yes (or regenerated via `prepare_data.py`) |
| `configs/vit_transformer.yaml` | Model architecture & decoding defaults (`beam_width=3`, `max_gen_length=30`) | `1.86 KB` (`1,901` bytes) | Yes |
| `configs/base.yaml` | Shared dataset, normalization, and hardware defaults | `1.78 KB` (`1,824` bytes) | Yes |

## 2. Downloading and Verifying the Pretrained Checkpoint

Download [`best_model.pth`](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth) (`374.22 MB` / `392,397,949` bytes) from [GitHub Release v1.0.0](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0) and verify its SHA-256 checksum (`9bb674474dc7c386b6edecc3f7532fc8df0e39a1dead49733a1f267ef0913b39`) on Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path checkpoints\vit_transformer | Out-Null
Invoke-WebRequest -Uri "https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth" -OutFile "checkpoints\vit_transformer\best_model.pth"
(Get-FileHash "checkpoints\vit_transformer\best_model.pth" -Algorithm SHA256).Hash -eq "9BB674474DC7C386B6EDECC3F7532FC8DF0E39A1DEAD49733A1F267EF0913B39"
```

## 3. Running Locally

```powershell
# Interactive Streamlit app (http://localhost:8501)
python -m streamlit run app/streamlit_app.py

# CLI single-image inference
python -m scripts.predict_caption --arch vit_transformer --checkpoint checkpoints/vit_transformer/best_model.pth --image path/to/image.jpg --method beam --beam-width 3
```

## 4. Resource Management & Security Controls

- **Model Caching ([app/utils/model_manager.py](../app/utils/model_manager.py))**: `@st.cache_resource` loads the ViT-Transformer checkpoint once per `(device, checkpoint_path, vocab_path)` under `eval()` + `torch.inference_mode()` with `pretrained_override=False` (offline weight restoration).
- **CPU / GPU Handling**: `Auto` uses CUDA (`~360 MB` VRAM) when available and automatically falls back to CPU (`~343–371 ms`/image benchmarked) without failing. If CUDA OOM occurs, cached CUDA models are released (`gc.collect()` + `torch.cuda.empty_cache()`) and prediction retries on CPU.
- **Upload Safety ([app/utils/image_validation.py](../app/utils/image_validation.py))**: Enforces Pillow header verification (`JPG`/`JPEG`/`PNG`/`WEBP`), `10 MB` upload cap, `16..8192` px bounds (`40M` max pixels), EXIF orientation normalization, `RGB` conversion, and SHA-256 stale-result invalidation. Uploaded images remain strictly in memory and are never transmitted externally.
- **Registry-Restricted Windows Hosts**: [app/streamlit_app.py](../app/streamlit_app.py) wraps `mimetypes.init()` with an in-memory MIME fallback if Windows Registry read access is denied.
