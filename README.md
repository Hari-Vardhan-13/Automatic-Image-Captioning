# CaptionVision AI

**Turn images into words.**

![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![PyTorch 2.14.1](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![Backbone ViT-B/16](https://img.shields.io/badge/Encoder-ViT--B%2F16-4F46E5)
![Tests 47 Passing](https://img.shields.io/badge/Tests-47%20Passing-16A34A)

An end-to-end PyTorch image captioning system and local Streamlit web application powered by a frozen **ViT-B/16** spatial patch encoder and a cross-attentive **Transformer Text Decoder**, trained and evaluated on the Flickr8k benchmark alongside a **ResNet50 + LSTM** research baseline.

---

## Overview

**CaptionVision AI** automatically generates natural-language descriptions for uploaded images entirely on your local machine—without calling external cloud vision or captioning APIs.

- **Interactive Workflow**: Upload any `JPG`, `JPEG`, `PNG`, or `WEBP` image, inspect validated dimensions and metadata, generate a caption with one click (using default Beam Search or optional Greedy Decoding), and export predictions as plain text (`.txt`) or structured JSON (`.json`).
- **Model Selection Rationale**: Both a **CNN-LSTM** baseline (`ResNet50` + 1-layer `LSTM`) and a **ViT-Transformer** (`ViT-B/16` + 2-layer cross-attentive `Transformer` decoder) were trained and benchmarked under identical Flickr8k splits and vocabulary. **ViT-Transformer (Epoch 26)** was selected for application deployment after outperforming CNN-LSTM across all six held-out test metrics (`23.23%` vs. `19.61%` BLEU-4, `42.95%` vs. `39.88%` METEOR, `46.56%` vs. `43.24%` ROUGE-L), while the CNN-LSTM codebase and evaluation outputs remain preserved for reproducibility.

---

## Application Preview

| Home View (Ready State) | Generated Caption & Advanced Settings |
| :---: | :---: |
| ![CaptionVision AI Home](outputs/app/screenshots/01_vit_home.png) | ![CaptionVision AI Generated Caption](outputs/app/screenshots/02_vit_generated_caption.png) |

---

## Features

- **Natural-Language Captioning**: Generates descriptive captions locally using a `2`-layer cross-attentive Transformer text decoder.
- **Spatial Patch Encoding**: Frozen ImageNet-pretrained `ViT-B/16` retains all `196` spatial patch embeddings (`[196, 768] -> [196, 256]`) instead of collapsing features via global pooling.
- **Local Image Uploads**: Supports `JPG`, `JPEG`, `PNG`, and `WEBP` up to `10 MB` with live preview, dimensions, and file size display.
- **Flexible Decoding**: Supports length-normalized **Beam Search** (`beam_width=3` default, `2–7`) and **Greedy Decoding**, with configurable maximum caption length (`30` default, `10–40`).
- **Automatic Hardware Selection**: Selects **CUDA GPU** when available and falls back seamlessly to **CPU**, including automatic GPU cache clearing and CPU fallback on CUDA out-of-memory errors.
- **Latency Transparency**: Displays actual preprocessing, inference, and total runtime timings per request.
- **One-Click Exports**: Downloads clean `.txt` captions and structured `.json` metadata payloads.
- **Strict Local Privacy**: All preprocessing and PyTorch inference run offline in memory with zero external API calls.
- **Defensive Validation**: Inspects true Pillow image headers (never trusting file extensions alone), normalizes EXIF orientation tags, converts inputs cleanly to `RGB`, and invalidates stale results on new uploads.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Image (JPG / PNG / WEBP)"] --> B["Image Validation (Pillow Header, EXIF, RGB)"]
    B --> C["Image Preprocessing (224x224, ImageNet Norm)"]
    C --> D["ViT-B/16 Encoder (Frozen Backbone)"]
    D --> E["Visual Patch Embeddings (196 x 768 -> 196 x 256)"]
    E --> F["Transformer Decoder (2 Layers, 4 Heads, Cross-Attn)"]
    F --> G["Caption Generation (Beam Search w=3 / Greedy)"]
    G --> H["Streamlit Output (Caption Card, Timings, TXT/JSON)"]
```

- **Visual Encoder ([src/models/vit_encoder.py](src/models/vit_encoder.py))**: Loads torchvision `ViT-B/16`, replaces the classification head with `nn.Identity()`, excludes the `CLS` token (`x[:, 1:, :]`), keeps the `85.80M`-parameter backbone frozen in `eval()` mode, and projects `196` spatial patch vectors from `768` to `256` dimensions via a trainable linear layer.
- **Text Decoder ([src/models/transformer_decoder.py](src/models/transformer_decoder.py))**: Maps token IDs (`3,478`-word vocabulary) to `256`-D embeddings with sinusoidal positional encoding, applies causal self-attention masking and padding masks across `2` pre-norm Transformer decoder layers (`4` heads, `ffn_dim=1024`, `dropout=0.3`), attends visually over all `196` image patches, and projects to vocabulary logits.
- **Inference Engine ([src/inference/predictor.py](src/inference/predictor.py))**: Restores checkpoints offline (`pretrained_override=False`), verifies vocabulary SHA-256 compatibility, strips `<pad>`, `<start>`, `<end>`, and `<unk>`, and executes decoding under `eval()` + `torch.inference_mode()`.

Detailed architectural notes are available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Technology Stack

| Component | Technology | Verified Version | Purpose |
| :--- | :--- | :---: | :--- |
| Language | Python | `3.11.9` | Core runtime environment |
| Deep Learning | PyTorch / TorchVision | `2.14.1` / `0.29.1` | ViT-B/16, ResNet50, Transformer, LSTM, AMP |
| Web Frontend | Streamlit | `1.68.0` | Interactive CaptionVision AI interface |
| Imaging | Pillow | `13.0.0` | Header verification, EXIF rotation, RGB conversion |
| Numerics & Tables | NumPy / Pandas | `2.4.6` / `3.1.2` | Memmap caches, metric tables, CSV exports |
| Plotting | Matplotlib | `3.11.2` | Training curves and comparison visualizations |
| Evaluation Metrics | NLTK / rouge-score | `3.10.4` / `0.1.2` | Corpus BLEU-1..4, METEOR, ROUGE-L |
| Configuration & CLI | PyYAML / tqdm | `6.0.5` / `4.70.2` | YAML configs and pipeline progress bars |
| Testing | pytest | `9.2.0` | Unit, model, AppTest, and integration tests |

---

## Getting Started

### Hardware & Environment Requirements

| Scope | Minimum (Inference Only) | Recommended | Training from Scratch |
| :--- | :--- | :--- | :--- |
| **Python** | `3.11.x` (`>=3.11,<3.12`) | `3.11.9` | `3.11.9` |
| **CPU** | Modern 4-core x86_64 / ARM64 | 6+ core CPU | 6+ core CPU |
| **System RAM** | `4 GB` (CPU) / `8 GB` | `16 GB` | `16 GB` |
| **GPU** | **Not required** (CPU-only supported) | NVIDIA GPU with `>= 4 GB` VRAM (`CUDA 12.6`) | NVIDIA GPU `>= 4 GB` VRAM (`RTX 2050` verified) |
| **Disk Space** | `~2.5 GB` (Python env + `374 MB` checkpoint) | `~4 GB` | `~8–10 GB` (env + raw Flickr8k + `1.96 GiB` feature cache) |

- **CPU-Only Compatibility**: CaptionVision AI runs out of the box on CPU-only laptops (`~370.9 ms` benchmarked Beam `w=3` latency per image). An NVIDIA GPU accelerates inference (`~109.9 ms`, `~360 MB` VRAM) and is strongly recommended only if retraining from scratch.

---

## Installation

1. **Obtain the repository**:
   ```powershell
   git clone https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning.git
   ```
   Or download and extract the source archive from [GitHub](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning).
2. **Open the project directory**:
   ```powershell
   cd Automatic-Image-Captioning
   ```
3. **Create and activate a Python `3.11` virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux (`bash`/`zsh`, *untested independently*)**:
     ```bash
     python3.11 -m venv .venv
     source .venv/bin/activate
     ```
4. **Install PyTorch and TorchVision for your hardware first**:
   - **CPU-only (Windows / macOS / Linux)**:
     ```powershell
     pip install "torch>=2.14.1,<2.15" "torchvision>=0.29.1,<0.30"
     ```
   - **NVIDIA GPU with CUDA 12.6 (Windows / Linux)**:
     ```powershell
     pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
     ```
5. **Install the remaining dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
6. **Download the trained model checkpoint** from [GitHub Release v1.0.0](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0) into `checkpoints/vit_transformer/best_model.pth` (see [Model Weights and Required Artifacts](#model-weights-and-required-artifacts)).
7. **Launch CaptionVision AI**:
   ```powershell
   python -m streamlit run app/streamlit_app.py
   ```

---

## Model Weights and Required Artifacts

Trained `.pth` checkpoints are excluded from Git tracking due to GitHub file-size limits (`> 100 MB`). Cloning the source repository alone does **not** include the trained weights.

| File | Purpose | Expected Size | Status in Git | Raw File SHA-256 (first 16) |
| :--- | :--- | :---: | :--- | :--- |
| `checkpoints/vit_transformer/best_model.pth` | Trained **Epoch 26** ViT-Transformer weights + config | `374.22 MB` (`392,397,949` B) | **Release Asset** ([`v1.0.0`](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0)) | `9bb674474dc7c386...` |
| `data/processed/vocab.json` | `3,478`-token vocabulary (`<pad>=0..3`) | `115.6 KB` (`118,385` B) | **Included** (also reproducible via `prepare_data.py`) | `b5cb1477222901fa...` |
| `configs/vit_transformer.yaml` | ViT-Transformer architecture & decoding config | `1.86 KB` (`1,901` B) | **Included** | `a22feda7ad977d00...` |
| `configs/base.yaml` | Shared image size, normalization & seed config | `1.78 KB` (`1,824` B) | **Included** | `645b8ae21ba45d80...` |
| `.streamlit/config.toml` | Streamlit theme, `15 MB` upload cap & server defaults | `204` B | **Included** | — |

- **Vocabulary Fingerprint Verification**: At load time, `CaptionPredictor` verifies both `vocab_size == 3478` and the ordered vocabulary content fingerprint (`SHA-256: 6d249386b6b6a29b0bceac5b4d229ff0f8c512032135e53b41c1dd29dcb6e8fe`) embedded in `best_model.pth`.
- **Pretrained Checkpoint Download**: Download [`best_model.pth`](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth) (`374.22 MB` / `392,397,949` bytes) from [GitHub Release v1.0.0](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0) directly into `checkpoints/vit_transformer/best_model.pth`:
  - **Windows (PowerShell)**:
    ```powershell
    New-Item -ItemType Directory -Force -Path checkpoints\vit_transformer | Out-Null
    Invoke-WebRequest -Uri "https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth" -OutFile "checkpoints\vit_transformer\best_model.pth"
    ```
  - **macOS / Linux (`bash`/`zsh`, *untested independently*)**:
    ```bash
    mkdir -p checkpoints/vit_transformer
    curl -L -o checkpoints/vit_transformer/best_model.pth https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth
    ```
- **SHA-256 Checksum Verification**: Verify file integrity against the published release digest (`9bb674474dc7c386b6edecc3f7532fc8df0e39a1dead49733a1f267ef0913b39`):
  - **Windows (PowerShell)**:
    ```powershell
    (Get-FileHash "checkpoints\vit_transformer\best_model.pth" -Algorithm SHA256).Hash -eq "9BB674474DC7C386B6EDECC3F7532FC8DF0E39A1DEAD49733A1F267EF0913B39"
    ```
  - **macOS / Linux (`bash`/`zsh`, *untested independently*)**:
    ```bash
    echo "9bb674474dc7c386b6edecc3f7532fc8df0e39a1dead49733a1f267ef0913b39  checkpoints/vit_transformer/best_model.pth" | sha256sum -c -
    ```
- **Alternative (CLI / Single-Image Script)**: Once placed, you can also run offline CLI inference:
  ```powershell
  python -m scripts.predict_caption --arch vit_transformer --checkpoint checkpoints/vit_transformer/best_model.pth --image path/to/image.jpg --method beam --beam-width 3
  ```

---

## Running the Application

Start the local web server with the active virtual environment or explicitly via Windows `.venv`:

```powershell
python -m streamlit run app/streamlit_app.py
```

```powershell
# Windows explicit virtual environment executable
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

- **Local URL**: `http://localhost:8501`
- **VS Code**: Select **Launch CaptionVision AI** in the *Run and Debug* panel (`.vscode/launch.json`).

### Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `ModuleNotFoundError` (`torch`, `streamlit`, etc.) | Wrong Python interpreter or incomplete install | Activate `.venv` (or run `.\.venv\Scripts\python.exe -m ...`) and re-run `pip install -r requirements.txt`. |
| `Trained ViT-Transformer checkpoint missing` | Checkpoint not downloaded locally | Download [`best_model.pth`](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth) from [Release v1.0.0](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/tag/v1.0.0) into `checkpoints/vit_transformer/best_model.pth` (or train via [docs/TRAINING.md](docs/TRAINING.md)). |
| `Vocabulary file missing` or `SHA-256 mismatch` | Missing or mismatched `vocab.json` | Restore `data/processed/vocab.json` from the repository or regenerate with `python -m scripts.prepare_data`. |
| Banner shows `CPU Mode (CUDA Unavailable)` | CPU-only PyTorch installed or no NVIDIA driver | Normal behavior—inference runs cleanly on CPU. Install `+cu126` PyTorch wheels if an NVIDIA GPU is present. |
| `Port 8501 is already in use` | Another Streamlit process is running | Pass `--server.port 8502` or stop the existing Streamlit process. |
| Wrong Python version (`!= 3.11`) | Global Python picked up instead of `.venv` | Verify `python --version` is `3.11.x` inside `.venv` before running Streamlit or `pytest`. |

---

## Application Usage

1. **Upload an Image**: Drag and drop or browse a `JPG`, `JPEG`, `PNG`, or `WEBP` image (`<= 10 MB`). Preview, dimensions, detected format, and file size appear automatically.
2. **Adjust Advanced Settings *(Optional)***: Expand **Advanced Inference Settings** to switch between **Beam Search** (default, width `3`) and **Greedy Decoding**, tune max length (`10–40`, default `30`), or override compute device (`Auto` default, `CUDA`, or `CPU`).
3. **Generate Caption**: Click **Generate Caption**. Model weights are loaded lazily once and cached across reruns.
4. **Inspect Output**: Review the generated natural-language caption alongside device, decoding strategy, word count, inference duration, and total latency.
5. **Download or Reset**: Export **Download Caption (.txt)** or **Download Result (.json)**, or click **Reset / Clear** (uploading a new image automatically clears stale predictions).

---

## Model Performance

Evaluated on all **`1,000` unique held-out Flickr8k test images** against `5` original human references per image (`max_length=30`, `beam_width=3`, `length_penalty=0.7`), with single-image end-to-end latency benchmarked over `32` fixed validation images (`5` warm-up runs) on an NVIDIA RTX 2050 (`4 GB` VRAM) laptop.

| Metric | CNN-LSTM (Epoch 6) | ViT-Transformer (Epoch 26) | Difference (`ViT - CNN`) |
| :--- | :---: | :---: | :---: |
| **BLEU-1** | `59.48%` | **`65.08%`** | `+5.60 pp` (`+9.41%`) |
| **BLEU-2** | `41.67%` | **`47.26%`** | `+5.59 pp` (`+13.41%`) |
| **BLEU-3** | `28.71%` | **`33.55%`** | `+4.84 pp` (`+16.86%`) |
| **BLEU-4** | `19.61%` | **`23.23%`** | `+3.62 pp` (`+18.46%`) |
| **METEOR** | `39.88%` | **`42.95%`** | `+3.07 pp` (`+7.70%`) |
| **ROUGE-L** | `43.24%` | **`46.56%`** | `+3.32 pp` (`+7.68%`) |
| **Repeated-Bigram Rate** | **`3.20%`** | `9.20%` | `+6.00 pp` |
| **CUDA Beam Mean Latency** | **`58.05 ms`** (`17.23 img/s`) | `109.86 ms` (`9.10 img/s`) | `1.89x` slower |
| **CPU Beam Mean Latency** | **`192.01 ms`** (`5.21 img/s`) | `370.90 ms` (`2.70 img/s`) | `1.93x` slower |
| **Total / Trainable Params** | `28.55M` / `5.04M` | `89.89M` / `4.09M` | `3.15x` total |

- *Interpretation Note*: BLEU-1..4, METEOR, and ROUGE-L measure n-gram and semantic overlap against reference captions; they are **not** classification accuracy. Paired bootstrap resampling (`2,000` resamples, `seed=42`) yields a Beam BLEU-4 gain of `+3.61 pp` (`95% CI: [+2.24, +4.95] pp`) for ViT-Transformer, justifying its selection for deployment despite CNN-LSTM's lower latency and repetition rate.

| Held-Out Caption Quality | Quality vs. Latency Trade-Off |
| :---: | :---: |
| ![Caption Quality Comparison](outputs/comparison/caption_quality_comparison.png) | ![Quality vs Latency Trade-Off](outputs/comparison/quality_latency_tradeoff.png) |

Additional convergence curves, bootstrap tables, and failure analyses are in [outputs/comparison/comparative_analysis.md](outputs/comparison/comparative_analysis.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Dataset and Training

Models were trained on the official **Flickr8k** benchmark splits (`6,000` train / `30,000` captions; `1,000` validation / `5,000` captions; `1,000` test / `5,000` captions, zero image overlap) using a `3,478`-token training-only vocabulary (`min_word_freq=3`), `224 x 224` RGB ImageNet normalization, frozen pretrained visual encoders, and pre-extracted feature caches (`float16` disk-backed memmap patches `[N, 196, 768]` for ViT-B/16; `float32` vectors `[N, 2048]` for ResNet50).

> **Inference-only users do not need Flickr8k or retraining.** The commands below are only for reproducing training or research benchmarks from scratch (see [docs/TRAINING.md](docs/TRAINING.md)):

```powershell
# 1. Download Flickr8k and build official manifests + vocabulary
python -m src.data.download
python -m scripts.prepare_data --config configs/base.yaml

# 2. Cache frozen visual features (train & val splits only) and train ViT-Transformer
python -m scripts.cache_vit_features --config configs/vit_transformer.yaml --batch-size 16
python -m scripts.train_vit_transformer --config configs/vit_transformer.yaml

# 3. Evaluate on held-out test split and regenerate Phase 8 comparison outputs
python -m scripts.evaluate_model --checkpoint checkpoints/vit_transformer/best_model.pth --output-dir outputs/vit_transformer/evaluation
python -m scripts.compare_models --output-dir outputs/comparison
```

*(Note: METEOR scoring requires NLTK `wordnet` and `omw-1.4`, installable via `python -m nltk.downloader wordnet omw-1.4`.)*

---
## Download Pretrained Model

CaptionVision AI provides a pretrained ViT-Transformer checkpoint for image caption generation without requiring model retraining.

**[Download best_model.pth (374.22 MiB)](https://github.com/Hari-Vardhan-13/Automatic-Image-Captioning/releases/download/v1.0.0/best_model.pth)**

| Model information | Details |
|---|---|
| Architecture | ViT-B/16 + Transformer Decoder |
| Training dataset | Flickr8k |
| Best epoch | 26 |
| Vocabulary size | 3,478 |
| BLEU-4 | 23.23% |
| METEOR | 42.95% |
| ROUGE-L | 46.56% |

Place the downloaded checkpoint at:

`checkpoints/vit_transformer/best_model.pth`

After installing the required dependencies, launch the Streamlit application:

`python -m streamlit run app/streamlit_app.py`

No training dataset or model retraining is required for inference.
## Project Structure

```text
Automatic-Image-Captioning/
├── .streamlit/                 # Streamlit theme and upload configuration
├── .vscode/                    # Portable VS Code interpreter & Run/Debug configs
├── app/                        # CaptionVision AI Streamlit application (ViT-only UI)
│   ├── assets/                 # Custom CSS styling
│   ├── components/             # Hero header, caption cards, uploader & exports
│   ├── utils/                  # Image validation, session state, cached model manager
│   └── views/                  # Dedicated Generate Caption view
├── configs/                    # YAML configs (base.yaml, vit_transformer.yaml, cnn_lstm.yaml)
├── docs/                       # Architecture, training, evaluation & deployment guides
├── scripts/                    # CLI scripts for prep, caching, training, eval & comparison
├── src/                        # Core PyTorch models, data pipelines, training & metrics
├── tests/                      # 47 automated pytest unit, AppTest & integration tests
├── checkpoints/                # [Git-excluded] Trained model .pth weights (place best_model.pth here)
├── data/                       # [Git-excluded except vocab.json] Flickr8k raw & processed splits/caches
├── outputs/                    # [Mostly Git-excluded] Tracks app screenshots & lightweight Phase 8 metrics
├── pyproject.toml              # Project metadata & pytest configuration
└── requirements.txt            # Reproducible Python dependencies
```

---

## Testing

Execute the full test suite from the repository root:

```powershell
python -m pytest -v
```

- **Verified Full Suite**: **`47 passed`** (`0` failed, `0` skipped) across `test_app.py`, `test_comparison.py`, `test_dataset_validation.py`, `test_environment.py`, `test_inference.py`, `test_metrics.py`, `test_models.py`, `test_preprocessing.py`, `test_training.py`, and `test_vit_models.py`.
- **Fresh-Clone Expectations**:
  - **Lightweight unit & UI tests** (image validation, synthetic model forward/backward/decoding checks, metrics, AppTest startup, synthetic training & comparison tests) run without raw datasets or checkpoints.
  - **Integration tests** covering full Flickr8k integrity, trained Epoch 6 / Epoch 26 checkpoint inference, live comparison artifacts, and CUDA operations automatically **skip or require** the corresponding local artifacts (`data/raw/flickr8k/`, `checkpoints/*/best_model.pth`, or a CUDA GPU).

---

## Limitations

- **Dataset Scope & Vocabulary**: Trained solely on Flickr8k (`6,000` training images) with a `3,478`-word closed vocabulary (`<unk>` for unseen rare words).
- **Repetition Without N-Gram Penalty**: Beam Search (`w=3`) does not enforce `no_repeat_ngram_size`, contributing to a `9.20%` repeated-bigram rate (`14.80%` under Greedy) on held-out test images.
- **Visual Grounding Errors**: Under frozen ImageNet `ViT-B/16` features, the model can miscount multi-object scenes, omit small foreground objects, misbind attributes across multiple people, or hallucinate common training priors on unfamiliar scenes.
- **Compute Footprint**: ViT-Transformer requires a `374.22 MB` checkpoint and `~1.96 GiB` of disk feature cache if retraining from scratch.
- **Metric Scope**: Automated reference metrics do not capture every aspect of semantic accuracy or human preference.

---

## Future Improvements *(Proposed)*

- **Decoding Controls**: Explicit no-repeat n-gram blocking and tunable length/coverage penalties.
- **Broader Training Data & Tokenization**: Scaling to Flickr30k or MS COCO with BPE/WordPiece subword tokenization to eliminate `<unk>` tokens.
- **Backbone Fine-Tuning**: Unfreezing top ViT encoder blocks with differential learning rates for stronger domain adaptation.
- **Edge & Cloud Deployment**: Dynamic INT8 quantization or ONNX Runtime export for faster CPU inference and containerized cloud hosting.
- **Multilingual Captioning**: Paired multilingual decoders or cross-lingual caption datasets.

---

## Acknowledgments and Licensing

- **Dataset**: **Flickr8k** (*Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics*, Hodosh et al., JAIR 2013). Raw Flickr8k images and captions remain subject to their original academic non-commercial/non-redistribution terms and are excluded from this repository.
- **Pretrained Backbones**: **ViT-B/16** (*An Image is Worth 16x16 Words*, Dosovitskiy et al., ICLR 2021) and **ResNet50** (*Deep Residual Learning for Image Recognition*, He et al., CVPR 2016) weights via `torchvision` (`ImageNet-1K` pretrained weights, subject to PyTorch/torchvision and ImageNet terms).
- **Architectures & Libraries**: Transformer (*Attention Is All You Need*, Vaswani et al., NeurIPS 2017), Show and Tell LSTM baseline (Vinyals et al., CVPR 2015), and open-source tools including PyTorch, Streamlit, Pillow, NumPy, Pandas, Matplotlib, NLTK, and `rouge-score`.
- **Repository License**: *No open-source software license has been assigned yet.* Users should seek maintainer confirmation before commercial use or redistribution.
