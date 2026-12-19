# Project Progress Log

## Phase 0: Environment Inspection and Project Planning — Completed
- **Summary**: Inspected OS, Python installations, CPU, RAM, NVIDIA RTX 2050 (4 GB VRAM, CUDA driver support up to 13.3), disk space (108.8 GiB free), and Git configuration.
- **Key Decisions**:
  - Selected Python 3.11.9 inside `.venv` (excluding legacy Python 3.7.0).
  - Confirmed local training on RTX 2050 is feasible for Flickr8k using FP16 AMP, batch size 8–16, and frozen pretrained visual encoders initially; Google Colab is not required for core phases.
  - Defined modular project layout and 10-phase roadmap.

## Phase 1: Project Structure and Dependency Setup — Completed
- **Git & Environment**:
  - Initialized Git repository on `main` branch and configured `.gitignore` (excluding `data/raw/*`, `data/processed/*`, `checkpoints/*`, `outputs/*`, `.venv/`, caches, and credentials).
  - Created isolated `.venv` using Python 3.11.9.
- **Dependencies Installed**:
  - `torch==2.14.1+cu126` and `torchvision==0.29.1+cu126` (CUDA 12.6, cuDNN 91002).
  - `streamlit==1.68.0`, `nltk==3.10.4`, `rouge_score==0.1.2`, `PyYAML==6.0.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `tqdm==4.70.2`, `pillow==13.0.0`, `numpy==2.4.6`, `pytest==9.2.0`.
  - Pinned dependencies and CUDA install commands in `requirements.txt`.
- **Configuration & VS Code Support**:
  - Created `configs/base.yaml` with RTX 2050 defaults (`batch_size: 16`, `grad_accum_steps: 2`, `freeze_encoder: true`, `use_amp: true`, `num_workers: 0`).
  - Configured `.vscode/settings.json`, `.vscode/launch.json`, `.vscode/extensions.json`, and `pyproject.toml`.
- **Verification**:
  - `scripts/verify_env.py` passed: CUDA available (`True`), GPU detected (`NVIDIA GeForce RTX 2050`, `4.0 GB` VRAM), FP32 & FP16 AMP GPU tensor operations verified.
  - `streamlit --version` returned `Streamlit, version 1.68.0`.
  - `pytest -v` passed all 5 tests in `tests/test_environment.py`.

## Phase 2: Dataset Acquisition and Exploratory Data Analysis — Completed
- **Dataset Acquisition (`src/data/download.py`)**:
  - Downloaded and extracted `Flickr8k_Dataset.zip` and `Flickr8k_text.zip` from `github.com/jbrownlee/Datasets` (UIUC Flickr8k release) into `data/raw/flickr8k/`, preserving original archives and annotation files.
- **Validation Findings (`outputs/eda/validation_report.json`)**:
  - Images on disk: **8,091** JPEG files (`RGB`), **0** corrupted images.
  - Caption records: **40,460** total across **8,092** unique image IDs (`5` captions per image), **0** empty captions.
  - Anomalies detected for Phase 3 cleanup: **1** missing referenced image ID in `Flickr8k.token.txt` (`2258277193_586949ec62.jpg.1`), and **14** exact duplicate `(image_id, lowercase_caption)` pairs.
  - Official split files preserved (`Flickr_8k.trainImages.txt`: 6,000, `Flickr_8k.devImages.txt`: 1,000, `Flickr_8k.testImages.txt`: 1,000) with **0** missing files/captions and **0** image overlap across splits (91 unsplit images remain outside the 8,000 official split).
- **EDA & Visualizations (`scripts/explore_data.py`, `outputs/eda/eda_summary.json`)**:
  - Image dimensions: width `164–500 px` (mean `457.87`), height `127–500 px` (mean `397.25`), aspect ratio `0.328–3.937` (median `1.3333`).
  - Caption word lengths: min `1`, max `37`, mean `10.82`, median `10.0`, 95th percentile `18.0`, 99th percentile `22.0`.
  - Vocabulary: `437,660` total word tokens, `8,493` unique words (`4,080` with frequency >= 3, `2,978` with frequency >= 5).
  - Saved 6 Matplotlib charts and JSON reports in `outputs/eda/`.

## Phase 3: Image and Caption Preprocessing — Completed
- **Official Splits (`src/data/splits.py`)**:
  - Generated deterministic official manifests in `data/processed/`: `train` (`6,000` images, `30,000` captions), `val` (`1,000` images, `5,000` captions), `test` (`1,000` images, `5,000` captions).
  - Zero image overlap across splits; excluded invalid reference `2258277193_586949ec62.jpg.1` (5 lines) and 91 images outside the official benchmark splits.
- **Caption Preprocessing & Vocabulary (`src/data/preprocessing.py`)**:
  - Implemented lowercase conversion, punctuation cleaning, whitespace normalization, and tokenization without stopword removal or lemmatization.
  - Fixed special tokens: `<pad>=0`, `<start>=1`, `<end>=2`, `<unk>=3`; configurable `max_caption_length=40`.
  - Built vocabulary exclusively from training captions at `min_word_freq=3` (`3,478` tokens; token coverage: `98.50%` train, `97.59%` val, `97.74%` test) and analyzed `min_freq` thresholds `2, 3, 5`.
- **Image Transforms & DataLoaders (`src/data/dataset.py`, `src/utils/config.py`)**:
  - Lazy disk loading, RGB conversion, `224x224` resize, ImageNet normalization, deterministic eval transforms, and optional train augmentation disabled initially.
  - Implemented `CaptionPairDataset`, `ImageEvalDataset`, dynamic padding collate (`padding_mask` & `attention_mask`), `batch_size=16` (fallback `8`), `num_workers=0`, `pin_memory=True` on CUDA.
- **Execution & Verification (`scripts/prepare_data.py`, `tests/test_preprocessing.py`)**:
  - Verified CPU and CUDA GPU (`cuda:0`) batch transfer with finite float32 tensors and zero leakage.

## Phase 4: CNN Encoder and LSTM Decoder Implementation — Completed
- **Modules Implemented**:
  - `src/models/cnn_encoder.py`: Pretrained torchvision `ResNet50` (`ResNet50_Weights.DEFAULT`), classification head removed, `2048 -> 256` trainable linear projection, frozen backbone kept in `eval()` mode during training, `extract_features()` and `project_features()` exposed for future feature caching.
  - `src/models/lstm_decoder.py`: Padding-aware word embedding (`256`), separate `init_h`/`init_c` linear+tanh projections, 1-layer LSTM (`512`), embedding & output dropout (`0.3`), linear vocab output (`vocab_size=3478` loaded dynamically), teacher-forcing input/target shifting (`[:, :-1]` / `[:, 1:]`).
  - `src/models/cnn_lstm_model.py`: End-to-end `CNNLSTMModel` supporting teacher-forced forward pass, batched greedy decoding, and length-normalized beam search (`eval()` + `torch.inference_mode()`, `PAD_ID`/`START_ID` masked after step 0, early `END_ID` stop).
  - `src/training/losses.py`: `CaptionCrossEntropyLoss` (`ignore_index=PAD_ID`, optional label smoothing `0.0`, token-weighted loss aggregation support).
  - `configs/cnn_lstm.yaml` & `scripts/verify_model.py` (`outputs/phase4_model_verification.json`).
- **Verification Highlights (RTX 2050, 4 GB VRAM)**:
  - Parameters: `28,547,286` total (`5,039,254` trainable, `23,508,032` frozen).
  - Forward/backward pass verified in FP32 and FP16 AMP for `batch_size=8` (`174.76 MB` peak allocated AMP) and `batch_size=16` (`221.56 MB` peak allocated AMP, `286.0 MB` reserved).
  - All trainable gradients finite; zero gradients on frozen backbone; BatchNorm running stats confirmed unchanged.
  - Added `tests/test_models.py` and VS Code **Run Model Verification** launch configuration.

## Phase 5: CNN-LSTM Model Training and Validation — Completed
- **Feature Caching (`src/data/feature_cache.py`, `scripts/cache_features.py`)**:
  - Cached raw `2048`-D ResNet50 features under `data/processed/features/resnet50/` for train (`6,000` images, `47.07 MB`, `101.16s`) and val (`1,000` images, `7.85 MB`, `17.1s`) only (never test).
  - Implemented fingerprint-based stale cache detection, chunked recovery, and online equivalence check (`max_abs_diff <= 0.00361`, `min_cosine_similarity >= 0.9999997`).
- **Training Pipeline (`src/training/trainer.py`, `scripts/train_cnn_lstm.py`, `configs/cnn_lstm.yaml`)**:
  - Implemented `AdamW` over trainable parameters only (`lr=0.001`, `weight_decay=0.0001`), exact token-weighted gradient accumulation (`grad_accum_steps=2`), FP16 AMP + `GradScaler`, gradient clipping (`1.0` after unscaling), `ReduceLROnPlateau(factor=0.5, patience=2)`, early stopping (`patience=5`), and atomic checkpointing (`best_model.pth`, `latest_model.pth`) with resume support.
- **Pre-Training & Full Training Results**:
  - Smoke test & subset overfitting sanity check passed (`8.083 -> 0.3506` in 25 steps; frozen backbone unchanged).
  - Full training ran `11` epochs (`386.03s`) before early stopping; **Best Epoch: `6`** (`val_loss = 2.8196`, `train_loss = 2.3937`, greedy `val_bleu4 = 15.36%`; peak greedy `val_bleu4 = 16.60%` at Epoch 8).
  - Peak GPU memory: `224.6 MB` allocated / `262.0 MB` reserved.
  - Exported loss/LR/duration/VRAM/BLEU-4 plots, CSV/JSON history, and validation sample predictions to `outputs/cnn_lstm/training/`.
  - Added `tests/test_training.py` and VS Code launch configs.

## Phase 6: CNN-LSTM Model Evaluation and Inference — Completed
- **Evaluation & Metrics (`src/evaluation/metrics.py`, `src/evaluation/evaluate.py`, `scripts/evaluate_model.py`)**:
  - Installed NLTK `wordnet` and `omw-1.4` inside `.venv/nltk_data` for METEOR synonym matching.
  - Implemented reusable Corpus BLEU-1..4 (`SmoothingFunction().method1`), image-mean max-ref METEOR, and image-mean max-ref ROUGE-L (`use_stemmer=False`).
  - Compared Greedy vs. Beam (`w=3`) vs. Beam (`w=5`) on the `1,000`-image validation split; selected **`beam_width=3`** (BLEU-4 `17.36%`, METEOR `37.68%`, ROUGE-L `41.66%`).
  - Evaluated Epoch 6 `best_model.pth` on all `1,000` unique held-out test images:
    - Greedy: BLEU-1 `57.70%`, BLEU-2 `39.55%`, BLEU-3 `26.46%`, BLEU-4 `17.58%`, METEOR `38.39%`, ROUGE-L `42.34%` (`8.7%` repeated bigrams).
    - Beam (`w=3`): BLEU-1 `59.48%`, BLEU-2 `41.67%`, BLEU-3 `28.71%`, BLEU-4 `19.61%`, METEOR `39.88%`, ROUGE-L `43.24%` (`3.2%` repeated bigrams).
- **Inference Engine & Benchmarking (`src/inference/predictor.py`, `scripts/predict_caption.py`, `scripts/benchmark_inference.py`)**:
  - Implemented reusable `load_cnn_lstm_checkpoint` (restores architecture without ImageNet weight downloads; verifies vocab SHA-256) and `CaptionPredictor`.
  - Benchmarked 32-image single-image end-to-end latency: CUDA Greedy `42.69 ms` (`23.43 img/s`), CUDA Beam `58.05 ms` (`17.23 img/s`), CPU Greedy `113.64 ms`, CPU Beam `192.01 ms`.
- **Error Analysis, Tests & VS Code Integration**:
  - Visually inspected test images against all 5 references; documented 11 error/success categories in `outputs/cnn_lstm/evaluation/error_analysis.md` and `qualitative_samples.png`.
  - Added `tests/test_metrics.py`, `tests/test_inference.py`, and VS Code launch configs (*Evaluate CNN-LSTM*, *Predict Image Caption*, *Run Inference Benchmark*).

## Phase 7: Vision Transformer + Transformer Text Decoder — Completed
- **Phase 7A — Architecture & Verification (`src/models/vit_encoder.py`, `src/models/transformer_decoder.py`, `src/models/vit_captioner.py`, `configs/vit_transformer.yaml`, `scripts/verify_vit_model.py`)**:
  - Implemented `ViTEncoder` using `ViT_B_16_Weights.DEFAULT` with CLS token excluded (`[B, 196, 768] -> [B, 196, 256]`) and frozen backbone kept in `eval()` mode.
  - Implemented 2-layer cross-attentive `TransformerCaptionDecoder` (`d_model=256`, `nhead=4`, `ffn_dim=1024`, `dropout=0.3`, causal masking, padding masks) and `ViTCaptioner`.
  - Parameter counts: `89,887,126` total (`4,088,470` trainable, `85,798,656` frozen).
  - Verified zero future-token leakage, cross-attention sensitivity, finite gradients, FP32/FP16 AMP compatibility, and GPU VRAM (`406.56 MB` allocated AMP at `bs=8`, selected with `grad_accum_steps=4`).
- **Phase 7B — Memmap Feature Caching & Pre-Training Checks (`src/data/feature_cache.py`, `scripts/cache_vit_features.py`)**:
  - Implemented disk-backed `MemmapFeatureStore` (`float16`, `data/processed/features/vit_b16/`) for train (`1,722.66 MB`, `289.53s`) and val (`287.11 MB`, `35.44s`), totaling `2,009.77 MB` (`1.963 GiB`) without loading into RAM.
  - Verified cached vs. online equivalence (`max_abs_diff = 0.00195`, `min_cosine_similarity >= 0.9999976`, model logit diff `8.34e-7`).
  - Pre-training `--smoke-test` passed: optimizer update, frozen backbone invariance, atomic checkpoint resume, and subset overfit sanity check (`8.356 -> 1.5538` in 30 steps).
- **Phase 7C — Training (`scripts/train_vit_transformer.py`)**:
  - Trained `30` epochs (`9,630.05s` total, `AdamW lr=0.0003`, effective batch `32`, `FP16 AMP`); **Best Epoch: `26`** (`val_loss = 2.8620`, `train_loss = 2.3974`, greedy `val_bleu4 = 20.36%`; peak greedy `val_bleu4 = 21.25%` at Epoch `23`).
  - Peak GPU memory: `443.8 MB` allocated / `496.0 MB` reserved; saved checkpoints and curves to `checkpoints/vit_transformer/` and `outputs/vit_transformer/training/`.
- **Phase 7D — Held-Out Evaluation, Benchmarks & Qualitative Analysis (`outputs/vit_transformer/evaluation/`)**:
  - Selected `beam_width=3` from validation decoding comparison (BLEU-4 `23.28%` vs. `20.37%` greedy and `23.22%` beam `w=5`).
  - Held-out test (`1,000` images): Greedy (`BLEU-1 62.84%`, `BLEU-4 21.15%`, `METEOR 41.92%`, `ROUGE-L 45.65%`); Beam `w=3` (`BLEU-1 65.08%`, `BLEU-2 47.26%`, `BLEU-3 33.55%`, `BLEU-4 23.23%`, `METEOR 42.95%`, `ROUGE-L 46.56%`).
  - End-to-end 32-image latency: CPU Greedy `342.74 ms`, CPU Beam `370.90 ms`, CUDA Greedy `90.20 ms`, CUDA Beam `109.86 ms`.
  - Extended `CaptionPredictor` (`arch="auto|cnn_lstm|vit_transformer"`), `scripts/predict_caption.py`, VS Code launch configs, `tests/test_vit_models.py`, `tests/test_training.py`, `tests/test_inference.py`, and documented 12 qualitative cases in `outputs/vit_transformer/evaluation/error_analysis.md` and `qualitative_samples.png`.

## Phase 8: Comparative Performance Analysis — Completed
- **Comparison Pipeline (`src/evaluation/compare.py`, `scripts/compare_models.py`)**:
  - Verified identical Flickr8k splits (`6,000 / 1,000 / 1,000`), identical `3,478`-token vocabulary, identical `1,000` test images & 5 reference captions, identical metric settings, validation-based selection, and unmodified CNN-LSTM baseline.
  - Compared Greedy and Beam (`w=3`) held-out test quality: ViT-Transformer Beam (`w=3`) improved BLEU-4 (`19.61% -> 23.23%`, `+3.62 pp` / `+18.46%`), METEOR (`39.88% -> 42.95%`, `+3.07 pp` / `+7.70%`), and ROUGE-L (`43.24% -> 46.56%`, `+3.32 pp` / `+7.68%`), with paired bootstrap `95% CI [+2.24, +4.95] pp` (`2,000` resamples, `seed=42`), while exhibiting higher repeated bigrams (`9.2%` vs. `3.2%`).
  - Analyzed computational trade-offs and the ViT Epoch `16` duration outlier (`2,672.99s` vs. `178.36s` median / `237.47s` mean across the remaining `29` epochs; `9,559.62s` vs. `6,886.63s` sum of epoch durations excluding Epoch 16).
  - Exported all CSVs, `comparison_summary.json`, `comparative_analysis.md`, and `14` comparison visualizations (including `23`-image `qualitative_comparison.png`: `12` random `seed=42` + `11` diagnostic cases) under `outputs/comparison/`.
  - Added `tests/test_comparison.py` and VS Code **Compare Captioning Models** launch configuration.

## Phase 9: Streamlit Application Development (CaptionVision AI — ViT-Transformer) — Completed
- **Deployment Selection**: Following Phase 8 experimental evaluation, **ViT-Transformer (Epoch 26)** was selected for deployment in **CaptionVision AI** (*Turn images into words.*) due to superior caption quality (`23.23%` vs. `19.61%` Beam BLEU-4), while preserving all CNN-LSTM source code, checkpoints, and research outputs intact.
- **Modular Streamlit Application (`app/`, `.streamlit/config.toml`)**:
  - Built minimal dedicated Generate Caption interface (`app/streamlit_app.py`, `app/views/generate_caption.py`) with blue-violet styling (`app/assets/style.css`), hero status header (`app/components/branding.py`), and compact collapsible **Advanced Inference Settings** (`Beam Search` width `3` / `Greedy`, max length `30`, `Auto/CUDA/CPU` device) and **About CaptionVision AI** sections.
  - Implemented Pillow header verification, EXIF orientation normalization, `RGB` conversion, `10 MB` size guard (`app/utils/image_validation.py`), SHA-256 stale-result session invalidation (`app/utils/session.py`), `@st.cache_resource` lazy checkpoint loading + CUDA OOM fallback (`app/utils/model_manager.py`), and `.txt` / `.json` downloads (`app/components/cards.py`).
- **Verification & VS Code Integration**:
  - Verified live application at `http://localhost:8501` via browser inspection on `2677656448_6b7e7702af.jpg` (`500 x 375 px`, `JPEG`, `135.1 KB`), generating `"a black and white dog is playing in a pool"` on CUDA (`Beam w=3`) with valid `.txt`/`.json` downloads and screenshots saved under `outputs/app/screenshots/`.
  - Added `tests/test_app.py` (`4` AppTest, validation, session-state, and real CPU/CUDA ViT integration tests) and added **Launch CaptionVision AI** to `.vscode/launch.json`.

## Phase 10: Professional GitHub Repository Preparation — Completed
- **Repository & Fresh-Install Audit**:
  - Audited `app/`, `src/`, `scripts/`, `configs/`, and `tests/` for hardcoded user paths, secrets, broken imports, and obsolete multi-page references (`0` occurrences found).
  - Verified exact artifact checksums (`checkpoints/vit_transformer/best_model.pth`: `374.22 MB` / `392,397,949` bytes, `SHA-256: 9bb67447...`; `data/processed/vocab.json`: `115.6 KB` / `118,385` bytes, `SHA-256: b5cb1477...`, token fingerprint `6d249386...`).
- **Gitignore & Dependency Portability**:
  - Updated `.gitignore` to exclude large binaries (`checkpoints/*` `1,043.82 MB`, `data/raw` + feature caches `4,207.54 MB`, heavy `outputs/*`, `qualitative_comparison.png` `17.2 MB`, `browser_evidence/`, `browser_sandbox/`) while explicitly tracking README-referenced app screenshots (`outputs/app/screenshots/*.png`), lightweight Phase 8 metrics/charts (`outputs/comparison/`), and `data/processed/vocab.json` (`115.6 KB`).
  - Updated `requirements.txt` with PEP 440 PyTorch bounds (`torch>=2.14.1,<2.15`, `torchvision>=0.29.1,<0.30`) and clear CPU-only vs. NVIDIA CUDA 12.6 instructions so installs work on both CPU/macOS/Linux and Windows CUDA systems without breaking existing wheels.
- **Developer Documentation & README**:
  - Rewrote `README.md` as a developer-ready GitHub landing page (Mermaid architecture diagram, embedded screenshots, fresh-install guide, required artifacts & distribution guidance, held-out Flickr8k performance table, separate optional training commands, limitations, and attributions).
  - Created concise technical guides: `docs/ARCHITECTURE.md`, `docs/TRAINING.md`, `docs/EVALUATION.md`, and `docs/DEPLOYMENT.md`.
- **Verification**:
  - Ran `git status` / tracked-file size verification and complete `pytest -v` regression suite (`47 passed`).

- **GitHub Publication & Release (`v1.0.0`)**:
  - Published source repository at `https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning` and release `v1.0.0` (`https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0`) with pretrained checkpoint asset `best_model.pth` (`392,397,949` bytes, `SHA-256: 9bb674474dc7c386b6edecc3f7532fc8df0e39a1dead49733a1f267ef0913b39`).
  - Updated `README.md`, `docs/DEPLOYMENT.md`, and `PROJECT_PROGRESS.md` with verified release download links, Windows PowerShell download commands, and SHA-256 verification steps.

## Project Status
- **All 10 phases complete — repository and `v1.0.0` pretrained checkpoint release published on GitHub.**
