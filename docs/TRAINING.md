# Dataset Preparation and Model Training

## 1. Flickr8k Acquisition and Official Splits

1. Download and validate Flickr8k into `data/raw/flickr8k/` (UIUC / `jbrownlee/Datasets` release):
   ```powershell
   python -m src.data.download
   ```
2. Build official image-level splits (`6,000` train / `1,000` val / `1,000` test, zero overlap, excluding corrupt entry `2258277193_586949ec62.jpg.1`) and training-only vocabulary (`3,478` tokens at `min_word_freq=3`):
   ```powershell
   python -m scripts.prepare_data --config configs/base.yaml
   ```

## 2. Feature Caching (Train and Validation Only)

Pre-extracting frozen backbone representations keeps training within `4 GB` VRAM (`NVIDIA RTX 2050`):
- **ViT-B/16 Memmap Cache (`float16`, `1.963 GiB`)**: Stores `[N, 196, 768]` patches lazily on disk under `data/processed/features/vit_b16/` (`verify_memmap_vs_online` max diff `<= 0.00195`, model logit diff `8.34e-7`):
  ```powershell
  python -m scripts.cache_vit_features --config configs/vit_transformer.yaml --batch-size 16
  ```
- **ResNet50 Cache (`float32`, `54.92 MB`)**: Stores `[N, 2048]` vectors under `data/processed/features/resnet50/`:
  ```powershell
  python -m scripts.cache_features --config configs/cnn_lstm.yaml --batch-size 32
  ```

## 3. Training & Smoke Verification

Run pre-training verification (cache integrity, optimizer step, frozen backbone invariance, and subset overfit check) before full training:

```powershell
# ViT-Transformer (best checkpoint saved at Epoch 26, val_loss=2.8620)
python -m scripts.train_vit_transformer --config configs/vit_transformer.yaml --smoke-test
python -m scripts.train_vit_transformer --config configs/vit_transformer.yaml

# ResNet50 + LSTM research baseline (best checkpoint saved at Epoch 6, val_loss=2.8196)
python -m scripts.train_cnn_lstm --config configs/cnn_lstm.yaml --smoke-test
python -m scripts.train_cnn_lstm --config configs/cnn_lstm.yaml
```

- **Shared Training Mechanics ([src/training/trainer.py](../src/training/trainer.py))**: `AdamW`, exact token-weighted gradient accumulation (including final partial group), `torch.amp.autocast` FP16 AMP + `GradScaler`, unscaled gradient clipping (`1.0`), `ReduceLROnPlateau(factor=0.5, patience=2)`, early stopping (`patience=5`), and atomic `best_model.pth` / `latest_model.pth` checkpointing with `--resume` support.
- **Hardware Tuning Notes**: `configs/vit_transformer.yaml` uses `batch_size=8`, `grad_accum_steps=4` (`~443 MB` peak VRAM); `configs/cnn_lstm.yaml` uses `batch_size=16`, `grad_accum_steps=2` (`~225 MB` peak VRAM). `num_workers=0` avoids Windows multiprocessing overhead.
