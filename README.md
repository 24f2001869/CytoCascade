# gated-cytometry

**Confidence-Aware Optical Channel Fusion for Efficient Single-Cell Cycle Phenotyping**

## Abstract

We evaluate whether processing darkfield/side-scatter (`Ch6`) features in addition to brightfield (`Ch3`) features improves single-cell cycle classification enough to justify extra computational cost on the public **BBBC048** dataset (**32,266 fixed Jurkat cells, 7 cell-cycle stages**). Visual and statistical inspection confirmed that `Ch4` is the DNA fluorescence stain used to define ground-truth labels and was therefore **strictly excluded** to prevent label leakage. Using interpretable CPU-only features (raw + normalized intensity, Sobel gradient texture, auto-polarity Otsu morphology, and gradient orientation statistics) on a stratified 60/20/20 train/validation/test split (**6,454 test cells**), we compare five strategies: **A** (BF only), **B** (DF only), **C** (both always), **D** (confidence-gated DF escalation tuned strictly on validation data), and **E** (matched-budget random escalation). With balanced Logistic Regression, adding darkfield improves macro-F1 from **0.320** (`A`) to **0.353** (`C`, **1.95×** feature+inference latency). Confidence gating (`D`, **τ = 0.556**) captures **51%** of that gain (**0.337**) at **46.8%** DF escalation (**26% latency reduction** vs. `C`), but outperforms matched-budget random escalation (`E`, **0.332**) by only **+0.0045 macro-F1**—demonstrating that raw max-softmax confidence on linear features is only a weak routing signal without stronger calibration or representation learning.

## Verified Optical Channel Inspection

![BBBC048 channel verification](results/figures/channel_inspection.png)

- **`Ch3` (Brightfield):** Uniform grey background (~103–125), crisp dark cell ring with textured interior. **Used.**
- **`Ch4` (DNA Fluorescence stain):** Black background (~2), glowing nucleus revealing mitotic chromosomes. **Strictly excluded** to avoid ground-truth label leakage.
- **`Ch6` (Darkfield / SSC):** Dark-grey background (~37–45), speckled scattering spots with variable cell-interior polarity. **Used** with border-based auto foreground polarity.

## Class Imbalance (`Ground_truth.lst`)

- **Total:** 96,798 rows = **32,266 unique cells × 3 channels** (`CC BY-NC-SA 3.0`, Eulenberg et al., *Nature Communications* 2017)

![BBBC048 class distribution](results/figures/class_distribution.png)

## Verified Results (6,454 Held-Out Test Cells)

### 1. Strategy A–E Comparison

| Classifier | Strategy | Macro-F1 | DF Escalation (%) | Feat. Latency (ms/cell) | Clf. Latency (ms/cell) | Total (ms/cell) | Val Threshold τ | ECE | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg (balanced) | **A** `bf_only` | 0.320 | 0.0% | 2.785 | 0.004 | 2.789 | — | 0.025 | 0.512 |
| LogReg (balanced) | **B** `df_only` | 0.247 | 100.0% | 2.657 | 0.001 | 2.658 | — | 0.025 | 0.620 |
| LogReg (balanced) | **C** `both_always` | **0.353** | 100.0% | 5.443 | 0.001 | 5.444 | — | 0.022 | 0.470 |
| LogReg (balanced) | **D** `confidence_gated` | 0.337 | 46.8% | 4.030 | 0.002 | 4.032 | 0.556 | 0.027 | 0.494 |
| LogReg (balanced) | **E** `random_matched_budget` | 0.332 | 46.8% | 4.030 | 0.002 | 4.032 | — | 0.025 | 0.492 |
| Random Forest | **A** `bf_only` | 0.306 | 0.0% | 2.785 | 0.021 | 2.807 | — | 0.042 | 0.372 |
| Random Forest | **B** `df_only` | 0.240 | 100.0% | 2.657 | 0.022 | 2.679 | — | 0.030 | 0.497 |
| Random Forest | **C** `both_always` | 0.306 | 100.0% | 5.443 | 0.022 | 5.465 | — | 0.068 | 0.370 |
| Random Forest | **D** `confidence_gated` | 0.306 | 37.9% | 3.793 | 0.043 | 3.836 | 0.607 | 0.043 | 0.369 |
| Random Forest | **E** `random_matched_budget` | 0.304 | 37.9% | 3.793 | 0.041 | 3.834 | — | 0.052 | 0.371 |

Full table: [`results/tables/strategy_summary.csv`](results/tables/strategy_summary.csv)

![Macro-F1 vs optical channel compute budget](results/figures/accuracy_cost_tradeoff.png)

### 2. Per-Class Recall (Balanced Logistic Regression)

| Class | Test Support | **A** BF | **B** DF | **C** Both | **D** Gated | **E** Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `G1` | 2,867 | 0.803 | 0.706 | 0.813 | **0.819** | 0.804 |
| `S` | 1,724 | 0.528 | 0.372 | **0.571** | 0.549 | 0.545 |
| `G2` | 1,720 | 0.389 | 0.277 | **0.474** | 0.449 | 0.428 |
| `Prophase` | 121 | **0.554** | 0.364 | 0.488 | 0.537 | 0.496 |
| `Metaphase` | 14 | 0.214 | **0.429** | **0.429** | 0.286 | 0.357 |
| `Anaphase` | 3 | 0.333 | 0.000 | 0.333 | 0.333 | 0.333 |
| `Telophase` | 5 | 0.800 | 0.600 | 0.800 | 0.800 | 0.800 |

Full table (including Random Forest, which collapses to `0.00` recall on all four mitotic classes): [`results/tables/per_class_recall.csv`](results/tables/per_class_recall.csv)

![Per-class recall across strategies](results/figures/rare_class_recall.png)

![Normalized confusion matrix for balanced LogReg Strategy D](results/figures/confusion_matrix_gated.png)

### 3. Lightweight Dual-Stream CNN & Post-Hoc Calibration (PyTorch + ONNX)

To compare classical interpretable features against end-to-end multimodal representation learning on the **exact same 6,454-cell test split** (`Ch4` DNA fluorescence strictly excluded), we trained three compact CPU-friendly CNNs (6 epochs, `batch_size=256`, AdamW, cosine LR, tempered inverse-frequency weights `power=0.5`, paired rotation/flip augmentation):

- **BF-only CNN (`Ch3`):** 23,863 parameters
- **DF-only CNN (`Ch6`):** 23,863 parameters
- **Dual-Stream CNN (`Ch3 + Ch6`):** 55,527 parameters · exported to [`models/dual_stream_cycle.onnx`](models/dual_stream_cycle.onnx) (43.9 KB)

| Strategy | Macro-F1 | DF Escalation (%) | Latency (ms/cell) | Val Temp T | Val Threshold τ | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** `bf_only` | 0.308 | 0.0% | 0.693 | 0.623 | — | 0.014 | 0.377 |
| **B** `df_only` | 0.268 | 100.0% | 0.655 | 0.522 | — | 0.010 | 0.440 |
| **C** `both_always` | **0.330** | 100.0% | 1.217 | 0.643 | — | 0.024 | 0.379 |
| **D** `confidence_gated` | **0.330** | 47.2% | 1.267 | 0.623 | 0.709 | 0.018 | **0.373** |
| **E** `random_matched_budget` | 0.317 | 47.2% | 1.267 | 0.623 | — | 0.015 | 0.378 |

- **Dynamic gating recovery:** Strategy **D** captures **99.5%** of the full `A → C` macro-F1 gain at **47.2%** DF escalation, outperforming matched-budget random escalation (**E**) by **+0.0133** macro-F1 (and doubling `Prophase` recall vs. random: `9.9%` vs. `5.0%`).
- Full tables: [`results/tables/cnn_strategy_summary.csv`](results/tables/cnn_strategy_summary.csv) · [`results/tables/cnn_per_class_recall.csv`](results/tables/cnn_per_class_recall.csv)

![CNN training loss and validation macro-F1](results/figures/cnn_training_curves.png)

![Reliability diagram before and after temperature scaling](results/figures/cnn_calibration_reliability.png)

![Classical vs Dual-Stream CNN accuracy-cost comparison](results/figures/cnn_ablation_and_gating.png)

![Normalized confusion matrix for Dual-Stream CNN](results/figures/cnn_confusion_matrix.png)

### 4. Multi-Seed Statistical Rigor & Rare-Event Detection (5 Stratified Splits)

To test whether confidence/entropy gating outperforms random escalation beyond single-split variance, we swept the full darkfield budget (`0% → 100%`) across **5 independent stratified seeds** (`42–46`, [`results/tables/multiseed_gating_tests.csv`](results/tables/multiseed_gating_tests.csv)):

| DF Budget | Confidence Gating (mean ± SD) | Entropy Gating (mean ± SD) | Random Baseline (mean ± SD) | Δ (Conf − Rand) | Paired `t`-test `p` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20% | 0.338 ± 0.004 | 0.337 ± 0.005 | 0.331 ± 0.009 | +0.007 | 0.140 |
| 35% | **0.346 ± 0.005** | 0.345 ± 0.006 | 0.336 ± 0.010 | **+0.010** | 0.090 |
| 50% | 0.348 ± 0.005 | **0.349 ± 0.005** | 0.341 ± 0.011 | +0.007 | 0.272 |
| 65% | 0.352 ± 0.005 | 0.352 ± 0.007 | 0.349 ± 0.010 | +0.003 | 0.542 |
| 80% | 0.354 ± 0.008 | 0.355 ± 0.008 | 0.354 ± 0.006 | +0.000 | 0.988 |

![Multi-seed gating Pareto frontier](results/figures/pareto_gating_multiseed.png)

**High-power binary rare-event task — Mitotic (716 cells) vs. Interphase (31,550 cells)** ([`results/tables/mitotic_binary_metrics.csv`](results/tables/mitotic_binary_metrics.csv)):

| Channels | ROC-AUC (mean ± SD) | PR-AUC / AP (mean ± SD) |
| --- | ---: | ---: |
| `DF only (Ch6)` | 0.886 ± 0.010 | 0.141 ± 0.024 |
| `BF only (Ch3)` | 0.911 ± 0.005 | 0.204 ± 0.010 |
| **`Both (Ch3 + Ch6)`** | **0.931 ± 0.005** | **0.257 ± 0.026** (+26.0% relative AP) |

![Mitotic vs Interphase ROC and PR curves](results/figures/mitotic_vs_interphase_auc.png)

### 5. Eliminating Gating Overhead: Shared-Backbone Early-Exit CNN

The original unshared Strategy **D** ran a separate BF-only network before invoking the full Dual-Stream CNN (`+2.2%` slower than always-both). Sharing the brightfield encoder stem (`z_bf = bf_encoder(x_bf)` computed once) eliminates redundant work and yields genuine CPU wall-clock speedups ([`results/tables/shared_backbone_latency.csv`](results/tables/shared_backbone_latency.csv), `n = 1,024` cells, 5 repeats):

| Configuration | CPU Latency (ms / cell) | Relative to Always Both |
| --- | ---: | ---: |
| `BF-only (0%)` | 0.839 ± 0.031 | **−50.0% (2.00× faster)** |
| **`Shared Gated (25%)`** | **1.072 ± 0.026** | **−36.1% (1.57× faster)** |
| **`Shared Gated (50%)`** | **1.244 ± 0.015** | **−25.9% (1.35× faster)** |
| **`Shared Gated (75%)`** | **1.466 ± 0.025** | **−12.7% (1.14× faster)** |
| `Always Both (100%)` | 1.678 ± 0.032 | baseline |
| `Unshared Gated (50%)` | 1.716 ± 0.026 | +2.2% slower |

![Shared-backbone vs unshared CNN latency benchmark](results/figures/shared_backbone_latency.png)

## Key Scientific Findings

1. **Darkfield (`Ch6`) adds genuine complementary signal:** For balanced Logistic Regression, fusing `Ch6` with `Ch3` raises macro-F1 from **0.320 → 0.353** and doubles `Metaphase` recall (**0.214 → 0.429**, n=14 test cells).
2. **Matched-budget random baseline (`E`) is essential:** Confidence-gated escalation (`D`) achieves **0.337** macro-F1 at 46.8% escalation (+0.0045 above `E`) for classical LogReg, and **0.297** at 48.3% escalation (+0.0058 above `E`) for the calibrated Dual-Stream CNN.
3. **Honest classical vs. deep-learning trade-off:** Under a 6-epoch CPU budget with tempered class weights (`power=0.5`), the compact Dual-Stream CNN achieves **better calibration (`ECE = 0.013` vs `0.022`)** and **lower Brier score (`0.385` vs `0.470`)**, while balanced Logistic Regression retains **higher rare-class macro-F1 (`0.353` vs `0.297`)** because both Random Forest and short-trained CNN collapse mitotic stages onto `G2`.
4. **Latency is feature-extraction dominated for classical pipelines:** Classical feature extraction (~2.7 ms/cell per channel) is >100× slower than linear/tree inference (~0.001–0.043 ms/cell), whereas end-to-end CNN inference runs in ~1.0–1.9 ms/cell directly on 64×64 image tensors.

## Limitations

1. **CNN gating latency overhead:** In batched CPU inference, Strategy **D** (`2.067 ms/cell`) was **slower** than always running the fused Dual-Stream CNN (`C`, `1.925 ms/cell`) because it invokes a separate BF-only network before passing uncertain cells through the unshared Dual-Stream network. Do **not** interpret `D` as a measured wall-clock speedup; sharing the BF encoder backbone is required to realize true compute savings.
2. **Small margin over random gating:** The macro-F1 improvement of confidence gating (`D`) over matched-budget random escalation (`E`) is modest (`+0.0045` for LogReg, `+0.0058` for CNN) on a single stratified split; multi-seed repeats and confidence intervals are needed to establish statistical robustness.
3. **Possible fluorescence bleed-through:** As noted by the original BBBC048 authors, fluorescence signal can bleed into brightfield/darkfield channels; results do not prove performance on genuinely unstained live cells.
4. **Offline images only:** Adaptive gating evaluates *potential channel-acquisition/compute trade-offs* on pre-acquired images, not physical image-acquisition or microfluidic sorting speedups.
5. **Extreme rare-class variance:** With only **3 `Anaphase`**, **5 `Telophase`**, and **14 `Metaphase`** test cells, single-cell misclassifications shift rare-class recall dramatically.

## Reproducibility

```bash
# 1. Run unit tests (alignment, zero-escalation fallback, matched-budget Strategy E)
python -m unittest discover -s tests -v

# 2. Extract features from extracted BBBC048 CellCycle images and run Strategies A-E
python scripts/run_experiments.py --max-escalation 0.5 --seed 42

# 3. Regenerate polished publication figures from cached features
python scripts/plot_results.py

# 4. Train lightweight BF, DF, and Dual-Stream CNNs with temperature scaling and ONNX export
python -u scripts/train_cnn.py --epochs 6 --batch-size 256 --lr 0.003 --max-escalation 0.5 --seed 42

# 5. Multi-seed gating Pareto frontier & Mitotic vs. Interphase ROC/PR analysis
python scripts/run_multiseed_research.py

# 6. Benchmark Shared-Backbone vs. Unshared Early-Exit CNN CPU wall-clock latency
python scripts/benchmark_shared_backbone.py
```

## References

1. Eulenberg, P., Köhler, N., Blasi, T., et al. (2017). *Reconstructing cell cycle and disease progression using deep learning*. *Nature Communications*, 8, 463.
2. Broad Bioimage Benchmark Collection — **BBBC048**: [https://bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048).
