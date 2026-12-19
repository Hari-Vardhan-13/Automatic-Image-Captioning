# System Architecture

## 1. Deployed Architecture: ViT-B/16 + Transformer Text Decoder (`ViTCaptioner`)

- **Visual Encoder ([src/models/vit_encoder.py](../src/models/vit_encoder.py))**:
  - Uses torchvision `ViT_B_16_Weights.DEFAULT` with the classification head replaced by `nn.Identity()`.
  - Drops the `CLS` token (`x[:, 1:, :]`) and retains all `196` spatial patch embeddings (`[B, 196, 768]`).
  - Frozen backbone parameters (`85,798,656`) remain in `eval()` mode during training; a trainable linear layer (`196,864` params) projects each patch token from `768` to `256` (`[B, 196, 256]`).
- **Text Decoder ([src/models/transformer_decoder.py](../src/models/transformer_decoder.py))**:
  - Padding-aware token embeddings (`256`-D, `padding_idx=0`) + sinusoidal positional encoding (`max_len=64`).
  - `2` pre-norm `TransformerDecoderLayer` blocks (`d_model=256`, `4` heads, `ffn_dim=1024`, `dropout=0.3`, `gelu`, `batch_first=True`).
  - Enforces a boolean upper-triangular causal attention mask (zero future-token leakage) and `tgt_key_padding_mask` (`PAD_ID=0`), with cross-attention over the `196` projected spatial tokens.
  - Linear output head maps decoder states (`[B, L-1, 256]`) to vocabulary logits (`[B, L-1, 3478]`) without applying softmax before `CaptionCrossEntropyLoss`.
- **Total Parameters**: `89,887,126` (`4,088,470` trainable / `85,798,656` frozen).

## 2. Research Baseline: ResNet50 + LSTM (`CNNLSTMModel`)

Preserved in [src/models/cnn_encoder.py](../src/models/cnn_encoder.py), [src/models/lstm_decoder.py](../src/models/lstm_decoder.py), and [src/models/cnn_lstm_model.py](../src/models/cnn_lstm_model.py) for comparative reproducibility:
- Frozen `ResNet50` global average pooling (`[B, 2048]`) projected to `256`-D (`524,544` projection params).
- Separate linear+`tanh` projections initialize 1-layer LSTM (`hidden_dim=512`, `embed_dim=256`, `dropout=0.3`).
- Total parameters: `28,547,286` (`5,039,254` trainable / `23,508,032` frozen).

## 3. Inference Pipeline ([src/inference/predictor.py](../src/inference/predictor.py))

1. **Image Validation ([app/utils/image_validation.py](../app/utils/image_validation.py))**: Pillow header verification (`JPG`/`JPEG`/`PNG`/`WEBP`, `<= 10 MB`, `16..8192` px), EXIF orientation normalization (`ImageOps.exif_transpose`), and `RGB` conversion.
2. **Preprocessing**: Deterministic resize to `224 x 224` and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. **Decoding**: Supports batched **Greedy** decoding and length-normalized **Beam Search** (`beam_width=3`, `length_penalty=0.7`, `max_gen_length=30`), masking `PAD_ID=0` and `START_ID=1` after initialization and stopping early on `END_ID=2`.
4. **Checkpoint Safety**: Restores architecture with `pretrained_override=False` (no ImageNet weight download at inference time) and verifies vocabulary size + SHA-256 fingerprint against [data/processed/vocab.json](../data/processed/vocab.json).
