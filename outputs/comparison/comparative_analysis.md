# Comparative Performance Analysis: CNN-LSTM vs. ViT-Transformer on Flickr8k

## 1. Experimental Methodology

- **Identical Dataset Splits & Vocabulary**: Both architectures trained on the exact same official Flickr8k splits (`6,000` train / `30,000` captions; `1,000` validation / `5,000` captions; `1,000` held-out test / `5,000` captions) with zero image-level overlap and the identical `3,478`-token training-only vocabulary (`SHA-256: 6d249386b6b6a29b...`).
- **Metric & Selection Discipline**: Both models used `src.data.preprocessing.tokenize_caption`, special-token stripping, Corpus BLEU-1..4 (`SmoothingFunction().method1`), image-mean max-ref METEOR, and image-mean max-ref ROUGE-L (`use_stemmer=False`). Checkpoints (`Epoch 6` vs. `Epoch 26`) and beam width (`beam_width=3` vs. greedy and `beam_width=5`) were chosen strictly on the validation split without touching the test split.
- **Experimental Integrity Verification**: All automated checks passed (`all_checks_passed = True`), confirming zero modification to the CNN-LSTM baseline after Phase 7.
- **Intentional Training & Architectural Differences**: `ResNet50 + LSTM` used `batch_size=16`, `grad_accum_steps=2`, `lr=0.001`, FP32 feature cache (`54.92 MB`), and early-stopped at Epoch `11`; `ViT-B/16 + Transformer` used `batch_size=8`, `grad_accum_steps=4`, `lr=0.0003`, disk-backed `float16` memmap cache (`2,009.77 MB`), and completed `30` epochs. Both ran on the same RTX 2050 (`4 GB` VRAM) with `seed=42`, `FP16 AMP`, and `num_workers=0`.

## 2. Architecture Comparison

| Dimension | CNN-LSTM Baseline | ViT-Transformer |
| :--- | :--- | :--- |
| Visual Encoder | Frozen ImageNet ResNet50 (`2048`-D global avg pool → `256`-D) | Frozen ImageNet ViT-B/16 (`196 x 768` spatial patches, CLS excluded → `196 x 256`) |
| Text Decoder | 1-layer LSTM (`hidden=512`, `embed=256`, `dropout=0.3`) | 2-layer Transformer Decoder (`d_model=256`, `4` heads, `ffn=1024`, `dropout=0.3`) |
| Visual Conditioning | Initial hidden & cell state projections (`init_h`, `init_c`) | Multi-head visual cross-attention at every decoder layer & generation step |
| Parameters (Total / Trainable / Frozen) | `28,547,286` / `5,039,254` / `23,508,032` | `89,887,126` / `4,088,470` / `85,798,656` |

## 3. Quantitative Evaluation (Held-Out Flickr8k Test Split, 1,000 Images)

### Beam Search (`beam_width=3`, `max_length=30`, `length_penalty=0.7`)

| Metric | CNN-LSTM (Ep 6) | ViT-Transformer (Ep 26) | Absolute Diff | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| BLEU-1 | `59.48` | `65.08` | `+5.60 pp` | `+9.41%` |
| BLEU-2 | `41.67` | `47.26` | `+5.59 pp` | `+13.41%` |
| BLEU-3 | `28.71` | `33.55` | `+4.84 pp` | `+16.86%` |
| BLEU-4 | `19.61` | `23.23` | `+3.62 pp` | `+18.46%` |
| METEOR | `39.88` | `42.95` | `+3.07 pp` | `+7.70%` |
| ROUGE-L | `43.24` | `46.56` | `+3.32 pp` | `+7.68%` |
| Avg Length (words) | `10.20` | `9.79` | `-0.41 words` | `-4.02%` |
| Repeated-Bigram Rate | `3.20` | `9.20` | `+6.00 pp` | `+187.50%` |

### Greedy Decoding (`max_length=30`)

| Metric | CNN-LSTM (Ep 6) | ViT-Transformer (Ep 26) | Absolute Diff | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| BLEU-1 | `57.70` | `62.84` | `+5.14 pp` | `+8.91%` |
| BLEU-2 | `39.55` | `45.27` | `+5.72 pp` | `+14.46%` |
| BLEU-3 | `26.46` | `31.36` | `+4.90 pp` | `+18.52%` |
| BLEU-4 | `17.58` | `21.15` | `+3.57 pp` | `+20.31%` |
| METEOR | `38.39` | `41.92` | `+3.53 pp` | `+9.20%` |
| ROUGE-L | `42.34` | `45.65` | `+3.31 pp` | `+7.82%` |
| Avg Length (words) | `10.40` | `10.15` | `-0.25 words` | `-2.40%` |
| Repeated-Bigram Rate | `8.70` | `14.80` | `+6.10 pp` | `+70.11%` |

### Paired Bootstrap Confidence Intervals for Corpus BLEU-4 (`2,000` Resamples, `seed=42`)

- **Beam (`w=3`)**: CNN-LSTM `19.61%` (`95% CI: [18.31%, 20.96%]`) vs. ViT-Transformer `23.23%` (`95% CI: [21.90%, 24.58%]`). Paired difference: **`+3.61 pp`** (`95% CI: [+2.24, +4.95] pp`, `p≈0.0000`, excludes zero: `True`).
- **Greedy**: CNN-LSTM `17.58%` (`95% CI: [16.41%, 18.78%]`) vs. ViT-Transformer `21.15%` (`95% CI: [19.89%, 22.48%]`). Paired difference: **`+3.57 pp`** (`95% CI: [+2.25, +4.87] pp`, `p≈0.0000`, excludes zero: `True`).
- *Note on metrics*: BLEU, METEOR, and ROUGE-L measure n-gram and semantic overlap against five human references, not classification accuracy.

## 4. Computational Efficiency & Anomaly Analysis

| Resource / Latency Dimension | CNN-LSTM | ViT-Transformer | Ratio / Comparison |
| :--- | :---: | :---: | :--- |
| Checkpoint File Size | `147.69 MB` | `374.22 MB` | `2.53x` larger |
| Feature Cache Size (Train+Val) | `54.92 MB` (`float32`) | `2009.77 MB` (`1.963 GiB`, `float16`) | `36.6x` larger |
| Cache Extraction Duration | `118.26s` | `324.97s` | `2.75x` longer |
| Total Training Duration | `379.52s` (`11` ep) | `9559.62s` (`30` ep) | `25.19x` total |
| Mean / Median Epoch Duration (All) | `34.50s` / `34.42s` | `318.65s` / `179.46s` | Mean `9.24x` |
| Mean / Median Epoch (Excl. Outlier) | `34.50s` / `34.42s` | `237.47s` / `178.36s` | Mean `6.88x` |
| Training Peak GPU VRAM (Alloc / Res) | `224.60` / `262.0 MB` | `443.80` / `496.0 MB` | Both comfortably within 4 GB |
| CUDA Greedy Latency (Mean / P95) | `42.69` / `50.12 ms` | `90.20` / `137.15 ms` | ViT `2.11x` slower |
| CUDA Beam (`w=3`) Latency (Mean / P95) | `58.05` / `68.99 ms` | `109.86` / `157.78 ms` | ViT `1.89x` slower |
| CPU Greedy / Beam Latency (Mean) | `113.64` / `192.01 ms` | `342.74` / `370.90 ms` | CPU Beam `1.93x` slower |
| Throughput (CUDA Beam / CPU Beam) | `17.23` / `5.21 img/s` | `9.10` / `2.70 img/s` | CNN `1.93x` higher on CPU |

- **Epoch 16 Anomaly Analysis**: Detected extreme statistical outlier(s) (`>=5x` median): `Epoch 16 (2672.99s, 14.9x median)`. Excluding this anomaly lowers ViT-Transformer's total training duration from `9559.62s` to `6886.63s` (`29` remaining epochs, mean `237.47s`, median `178.36s`; Epochs 14–15 were also moderately elevated at `576.63s` and `620.54s`). Because hardware telemetry was not logged per batch, random-access disk I/O contention or Windows page-cache pressure on the `1.72 GB` memmap file is the suspected cause rather than a proven bottleneck.

## 5. Training Convergence & Generalization

- **CNN-LSTM**: Converged rapidly (`Epoch 1 -> 6`, `val_loss` `3.2276 -> 2.8196`, `train_loss` `3.7999 -> 2.3937`), then exhibited increasing overfitting after Epoch 6 (`train_loss` dropped to `1.9783` at Epoch 11 while `val_loss` rose to `2.8634`), triggering early stopping at Epoch 11.
- **ViT-Transformer**: Converged more gradually under `lr=0.0003` (`val_loss` `3.8154 -> 2.8620` at Epoch 26; `train_loss` `4.4765 -> 2.3974`), with validation BLEU-4 continuing to climb past Epoch 15 (`20.51%`) up to `21.25%` (Epoch 23) and `20.36%` at the selected Epoch 26 checkpoint.
- **Loss vs. Caption Quality Divergence**: Notably, CNN-LSTM reached a slightly lower token cross-entropy (`2.8196` vs. `2.8620`) yet ViT-Transformer achieved substantially stronger generation quality on both validation and held-out test sets (`23.23%` vs. `19.61%` Beam BLEU-4). Cross-entropy reflects single-step next-token calibration under teacher forcing, whereas autoregressive decoding quality depends on sequence-level exposure stability and spatial visual grounding.

## 6. Qualitative Evaluation (`23` Paired Test Images, Beam `w=3`)

Images were inspected visually alongside all five official human reference captions. Random samples (`seed=42`, `n=12`) are explicitly separated from targeted diagnostic examples (`n=11`).

### Reproducible Random Subset (`seed=42`)

| Image ID | Visual Assessment | CNN-LSTM Beam (`w=3`) | ViT-Transformer Beam (`w=3`) |
| :--- | :--- | :--- | :--- |
| `3339140382_2e49bc324a.jpg` | Both Fail (Out-of-Domain Perspective) — Three skydivers above clouds; blue sky & white clouds mislead CNN ('surfing') and ViT ('snowboarder'). | *a man in a black wetsuit is surfing* | *a snowboarder jumps over the snow* |
| `2064790732_219e52e19c.jpg` | Both Partially Ground Crowd — Shirtless toddler running/dancing before street crowd; CNN captures group/stage, ViT hallucinates basketball. | *a group of children are playing on a stage* | *a group of young boys playing basketball on the street* |
| `1282392036_5a0328eb86.jpg` | Partial Scene / Costume Recognition — Women in colorful Renaissance costumes with child by cart on grass; both capture crowd/dressed-up scene partially. | *a girl in a pink dress is standing in front of a crowd* | *a group of people dressed in red dresses are sitting on a grassy field* |
| `3521374954_37371b49a4.jpg` | Both Fail (Uncommon Object) — Laughing toddler and boy playing a large drum indoors; both fail completely ('eating a peach' vs 'sitting on a horse'). | *a little girl in a blue dress is eating a peach* | *a little girl is sitting on a horse* |
| `2529116152_4331dabf50.jpg` | Both Fail (Extreme Pose) — Man breakdancing on one palm in front of yellow building; both hallucinate standard sports ('rock wall' vs 'skateboard'). | *a man in a white shirt and jeans is climbing a rock wall* | *a man in a black shirt is standing on a skateboard* |
| `2470486377_c3a39ccb7b.jpg` | Omitted Detail & ViT Repetition — Boy in black hoodie punching yellow bag held by boy in blue hoodie; ViT repeats 'a blue shirt', both miss bag. | *a man and a woman are standing in a field* | *a man in a blue shirt and a blue shirt is standing in a field* |
| `241347760_d44c8d3a01.jpg` | Both Hallucinate Prior — Portrait of Sooners #28 football player on sideline; CNN hallucinates 'holding a football', ViT hallucinates 'being tackled'. | *a football player in a red and white uniform is holding a football* | *a football player in a red uniform is being tackled* |
| `2170222061_e8bce4a32d.jpg` | Omitted Secondary Subject — Small speckled dog leaping behind a cow's tail on grass; both identify dog on grass while missing the cow. | *a small brown and white dog is running through the grass* | *a brown and white dog is running on the grass* |
| `3507076266_8b17993fbb.jpg` | Incorrect Action (Leading vs Riding) — Man in brown tweed jacket walking/leading a black draft horse; both misread leading beside the horse as riding/running on it. | *a horse and rider are riding horses* | *a man in a black jacket is running on a horse* |
| `197504190_fd1fc3d4b7.jpg` | Transformer Better (Activity & Count) — Two boys playing with a soccer ball on sunlit park grass; ViT identifies two people playing soccer, CNN sees only standing. | *a man and a woman are standing in a field* | *two men are playing soccer in a field* |
| `3411393875_a9ff73c67a.jpg` | CNN-LSTM Better (Truncated ViT) — Man in red 'Espana' shirt and woman in black shirt posing; CNN describes posing accurately, ViT confuses genders & truncates. | *a man and a woman are posing for a picture* | *two women in red shirts and white shirts are standing in front of a* |
| `3518126579_e70e0cbb2b.jpg` | Both Fail (Rare Object: Unicycle) — Man riding a unicycle down outdoor stone stairs; both mistake the unicycle for a skateboard. | *a boy in a red shirt is skateboarding on a skateboard* | *a boy rides a skateboard down a handrail* |

### Curated Diagnostic Subset (Disjoint from Random Subset)

| Image ID | Diagnostic Category & Ground Truth | CNN-LSTM Beam (`w=3`) | ViT-Transformer Beam (`w=3`) |
| :--- | :--- | :--- | :--- |
| `2677656448_6b7e7702af.jpg` | **Both Perform Well** — Brown-and-white dog swimming in blue pool; both capture dog & pool (ViT shifts brown to black). | *a white and brown dog is swimming in a pool* | *a black and white dog is playing in a pool* |
| `3072172967_630e9c69d0.jpg` | **Both Perform Well** — Four indoor basketball players competing; both identify group & sport (miss exact count 4). | *a group of men play basketball* | *a group of basketball players playing basketball* |
| `1167669558_87a8a467d6.jpg` | **Transformer Better (Attribute)** — Man in bright yellow t-shirt grimacing; ViT gets yellow shirt & gaze, CNN hallucinates black shirt + sunglasses. | *a man in a black shirt and sunglasses* | *a man in a yellow shirt is looking at the camera* |
| `447111935_5af98563e3.jpg` | **CNN-LSTM Better & ViT Repetition** — Two greyhounds in sweaters playing on grass; CNN gets exact count & action, ViT merges colors & repeats 'blue jacket'. | *two dogs are playing in a field* | *a black and white dog wearing a blue jacket is wearing a blue jacket* |
| `435827376_4384c3005a.jpg` | **CNN-LSTM Better (Scene Grounding)** — Couple carrying bags down a street; CNN gets walking down city street, ViT hallucinates three children. | *a group of people are walking down a city street* | *three children are standing in front of a building* |
| `2676764246_c58205a365.jpg` | **CNN-LSTM Better (Count) / ViT Action** — Three muzzled greyhounds racing on dirt track; CNN counts three accurately, ViT captures 'race'. | *three dogs are running on the sand* | *a group of dogs race through the sand* |
| `1258913059_07c613f7ff.jpg` | **Hallucinated Object & Miscount** — Three people at outdoor picnic table under umbrella; ViT hallucinates 'shopping cart', both undercount. | *two people sit on a bench in front of a building* | *a man is sitting on a bench with a shopping cart in front of a white building* |
| `2847615962_c330bded6e.jpg` | **Both Fail (Unusual Pose)** — Spotted dog upside-down on porch mattress; CNN hallucinates 'climbing up a tree', ViT predicts 'jumping on the ground'. | *a black and white dog is climbing up a tree* | *a dog is jumping on the ground* |
| `280706862_14c30d734a.jpg` | **Omitted Small Detail** — Black dog exiting water with white ball in mouth; both omit the prominent white ball. | *a black dog runs through the water* | *a black dog is running through the sand* |
| `3462454965_a481809cea.jpg` | **Miscounted & Phrase Repetition** — Three dark dogs running across scrubby grass by a pond; CNN repeats 'a black dog', ViT undercounts ('two') & adds 'woods'. | *a black dog and a black dog are running through the grass* | *two black dogs are running through the woods* |
| `2309860995_c2e2a0feeb.jpg` | **Transformer Repetition & Binding Error** — Woman in black coat facing camera with man in blue shirt behind; ViT binds 'blue' to her jacket and repeats 3x. | *a man in a black jacket is standing in front of a brick wall* | *a woman wearing a blue jacket and a blue jacket is wearing a blue jacket* |

## 7. Discussion & Architectural Trade-Offs

- **Spatial Patches vs. Global Pooling**: Preserving `196` `[768]` patch embeddings retains spatial cues that ResNet50's `[2048]` global average pool discards, helping attribute recognition on clear subjects (`1167669558_87a8a467d6.jpg`). However, spatial patches alone did not prevent small-object omissions (`280706862_14c30d734a.jpg`) or attribute misbinding across multiple people (`2309860995_c2e2a0feeb.jpg`).
- **Confounded Comparison Factors**: Because both the visual encoder (`ResNet50` vs. `ViT-B/16`), the text decoder (`LSTM` vs. `Transformer`), the learning rate (`0.001` vs. `0.0003`), and the number of epochs (`11` vs. `30`) differ between runs, the observed `+3.62 pp` Beam BLEU-4 difference reflects the combined system rather than isolated cross-attention alone.
- **Repetition Trade-Off**: Without an explicit n-gram blocking penalty, the Transformer decoder exhibited a higher repeated-bigram rate (`9.2%` Beam / `14.8%` Greedy) than CNN-LSTM (`3.2%` Beam / `8.7%` Greedy), visibly degrading captions like `447111935_5af98563e3.jpg` and `2309860995_c2e2a0feeb.jpg`.
- **Storage & Runtime Complexity**: ViT-Transformer uses `3.15x` more total parameters (`89.89M` vs. `28.55M`, though `4.09M` vs. `5.04M` trainable), `36.6x` larger training/val feature caches (`1.963 GiB` vs. `54.92 MB`), `2.53x` larger checkpoints (`374.22 MB` vs. `147.69 MB`), and roughly `1.89x` slower CUDA Beam inference (`109.86 ms` vs. `58.05 ms`).

## 8. Limitations

1. Single random seed (`42`) on Flickr8k (`6,000` training images); findings characterize this dataset/setup rather than universal architectural superiority.
2. Both frozen backbones rely on ImageNet pretraining without end-to-end fine-tuning, limiting domain adaptation on uncommon viewpoints (`3339140382_2e49bc324a.jpg`) or rare objects (`3518126579_e70e0cbb2b.jpg`).
3. Attention maps were not analyzed as causal explanations; attention weights reflect intermediate activations rather than definitive model reasoning.
4. Beam search lacked an explicit no-repeat n-gram constraint, disproportionately hurting ViT-Transformer on repeated noun phrases.

## 9. Practical Recommendations by Use Case

| Use Case | Recommended Model | Rationale |
| :--- | :--- | :--- |
| **Highest Caption Quality** | **ViT-Transformer (`beam_width=3`)** | Outperforms CNN-LSTM across all 6 test metrics (`+3.62 pp` BLEU-4, `+3.07 pp` METEOR, `+3.32 pp` ROUGE-L; paired bootstrap `95% CI [+2.24, +4.95] pp`). |
| **Real-Time GPU Inference** | **CNN-LSTM (Greedy or Beam `w=3`)** | `42.69 ms` (`23.43 img/s`) Greedy and `58.05 ms` (`17.23 img/s`) Beam on RTX 2050—roughly twice as fast as ViT-Transformer (`90.20` / `109.86 ms`). |
| **CPU-Only Deployment** | **CNN-LSTM (Greedy)** | `113.64 ms` (`8.80 img/s`) vs. `342.74 ms` (`2.92 img/s`) Greedy (`3.02x` faster) and `192.01 ms` vs. `370.90 ms` Beam. |
| **Resource-Constrained / Tight Storage** | **CNN-LSTM** | Smaller checkpoint (`147.69 MB`), smaller `54.92 MB` feature cache, `132.9 MB` inference VRAM, and `379.52s` training time. |
| **Academic Demonstration / Streamlit App** | **Both (Side-by-Side, Default ViT Beam `w=3`)** | Defaulting to ViT-Transformer maximizes caption quality while offering CNN-LSTM as a fast, low-repetition baseline toggle in Phase 9. |

## 10. Conclusion

On the official Flickr8k benchmark, replacing ResNet50 global average pooling + LSTM with frozen ViT-B/16 spatial patch tokens + a 2-layer cross-attentive Transformer decoder yielded consistent, statistically supported improvements on held-out test BLEU-1..4, METEOR, and ROUGE-L (`23.23%` vs. `19.61%` Beam BLEU-4). At the same time, CNN-LSTM remains meaningfully faster (`~1.89x` on CUDA Beam, `~3.02x` on CPU Greedy), far lighter to cache and train, and noticeably less prone to phrase repetition (`3.2%` vs. `9.2%` repeated bigrams), demonstrating a clear quality-versus-efficiency trade-off.
