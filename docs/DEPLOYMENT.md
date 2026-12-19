# Deployment and Runtime Guide

## 1. Required Inference Artifacts

Place these files relative to the repository root before starting **CaptionVision AI**:

| Artifact | Purpose | Expected Size | Included in Git? |
| :--- | :--- | :---: | :--- |
| `checkpoints/vit_transformer/best_model.pth` | Trained Epoch 26 ViT-Transformer weights + embedded config & vocab fingerprint | `374.22 MB` (`392,397,949` bytes) | No (`> 100 MB` limit; distribute separately) |
| `data/processed/vocab.json` | `3,478`-token vocabulary mapping (`<pad>=0`, `<start>=1`, `<end>=2`, `<unk>=3`) | `115.6 KB` (`118,385` bytes) | Yes (or regenerated via `prepare_data.py`) |
| `configs/vit_transformer.yaml` | Model architecture & decoding defaults (`beam_width=3`, `max_gen_length=30`) | `1.86 KB` (`1,901` bytes) | Yes |
| `configs/base.yaml` | Shared dataset, normalization, and hardware defaults | `1.78 KB` (`1,824` bytes) | Yes |

## 2. Running Locally

```powershell
# Interactive Streamlit app (http://localhost:8501)
python -m streamlit run app/streamlit_app.py

# CLI single-image inference
python -m scripts.predict_caption --arch vit_transformer --checkpoint checkpoints/vit_transformer/best_model.pth --image path/to/image.jpg --method beam --beam-width 3
```

## 3. Resource Management & Security Controls

- **Model Caching ([app/utils/model_manager.py](../app/utils/model_manager.py))**: `@st.cache_resource` loads the ViT-Transformer checkpoint once per `(device, checkpoint_path, vocab_path)` under `eval()` + `torch.inference_mode()` with `pretrained_override=False` (offline weight restoration).
- **CPU / GPU Handling**: `Auto` uses CUDA (`~360 MB` VRAM) when available and automatically falls back to CPU (`~343–371 ms`/image benchmarked) without failing. If CUDA OOM occurs, cached CUDA models are released (`gc.collect()` + `torch.cuda.empty_cache()`) and prediction retries on CPU.
- **Upload Safety ([app/utils/image_validation.py](../app/utils/image_validation.py))**: Enforces Pillow header verification (`JPG`/`JPEG`/`PNG`/`WEBP`), `10 MB` upload cap, `16..8192` px bounds (`40M` max pixels), EXIF orientation normalization, `RGB` conversion, and SHA-256 stale-result invalidation. Uploaded images remain strictly in memory and are never transmitted externally.
- **Registry-Restricted Windows Hosts**: [app/streamlit_app.py](../app/streamlit_app.py) wraps `mimetypes.init()` with an in-memory MIME fallback if Windows Registry read access is denied.
