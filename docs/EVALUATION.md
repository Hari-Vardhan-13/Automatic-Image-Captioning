# Evaluation Methodology and Comparative Findings

## 1. Metric Conventions ([src/evaluation/metrics.py](../src/evaluation/metrics.py))

All evaluations strip `<pad>`, `<start>`, `<end>`, and `<unk>`, tokenize consistently via `src.data.preprocessing.tokenize_caption`, and score each image against all `5` original human reference captions:
- **Corpus BLEU-1..4**: `nltk.translate.bleu_score.corpus_bleu` with `SmoothingFunction().method1`.
- **METEOR**: Image-level mean of `nltk.translate.meteor_score.meteor_score` (requires NLTK `wordnet` and `omw-1.4`).
- **ROUGE-L**: Image-level mean of max F-measure across the `5` references (`rouge_score`, `use_stemmer=False`).

*Note*: These metrics measure n-gram and semantic reference similarity, not classification accuracy.

## 2. Reproducing Evaluations

```powershell
# Held-out test evaluation + 32-image latency benchmark
python -m scripts.evaluate_model --checkpoint checkpoints/vit_transformer/best_model.pth --output-dir outputs/vit_transformer/evaluation
python -m scripts.evaluate_model --checkpoint checkpoints/cnn_lstm/best_model.pth --output-dir outputs/cnn_lstm/evaluation

# Phase 8 comparative analysis & paired bootstrap (2,000 resamples, seed=42)
python -m scripts.compare_models --output-dir outputs/comparison
```

## 3. Summary Results (1,000 Held-Out Test Images, Beam `w=3`)

| Metric | CNN-LSTM (Epoch 6) | ViT-Transformer (Epoch 26) | Difference (`ViT - CNN`) |
| :--- | :---: | :---: | :---: |
| BLEU-1 | `59.48%` | `65.08%` | `+5.60 pp` (`+9.41%`) |
| BLEU-4 | `19.61%` | `23.23%` | `+3.62 pp` (`+18.46%`) |
| METEOR | `39.88%` | `42.95%` | `+3.07 pp` (`+7.70%`) |
| ROUGE-L | `43.24%` | `46.56%` | `+3.32 pp` (`+7.68%`) |
| Repeated-Bigram Rate | `3.20%` | `9.20%` | `+6.00 pp` |
| CUDA Beam Latency (32 imgs) | `58.05 ms` | `109.86 ms` | `1.89x` slower |
| CPU Beam Latency (32 imgs) | `192.01 ms` | `370.90 ms` | `1.93x` slower |

- **Paired Bootstrap (`2,000` resamples, `seed=42`)**: ViT-Transformer Beam BLEU-4 gain is `+3.61 pp` (`95% CI: [+2.24, +4.95] pp`).
- **Training Timing Anomaly**: ViT Epoch 16 took `2,672.99s` (`14.9x` median; suspected disk/page-cache contention on the `1.72 GB` memmap cache), raising total training duration from `6,886.63s` (`29` normal epochs, mean `237.47s`, median `178.36s`) to `9,559.62s`. Full analysis is preserved in [outputs/comparison/comparative_analysis.md](../outputs/comparison/comparative_analysis.md).
