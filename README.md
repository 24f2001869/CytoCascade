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

## Key Scientific Findings

1. **Darkfield (`Ch6`) adds genuine complementary signal:** For balanced Logistic Regression, fusing `Ch6` with `Ch3` raises macro-F1 from **0.320 → 0.353** and doubles `Metaphase` recall (**0.214 → 0.429**, n=14 test cells).
2. **Matched-budget random baseline (`E`) is essential:** Confidence-gated escalation (`D`) achieves **0.337** macro-F1 at 46.8% escalation, only **+0.0045** above random escalation (`E`, **0.332**). Reporting `D` without `E` would overstate the benefit of naive max-softmax gating.
3. **Class-imbalance behavior:** Despite `class_weight="balanced"`, Random Forest collapses to **0.00 recall** on every mitotic stage (`Prophase`, `Metaphase`, `Anaphase`, `Telophase`), whereas balanced Logistic Regression retains substantial rare-class sensitivity.
4. **Latency is feature-extraction dominated:** Feature extraction (~2.7 ms/cell per channel) is >100× slower than classifier inference (~0.001–0.043 ms/cell), confirming why measuring both separately is critical.

## Limitations

1. **Possible fluorescence bleed-through:** As noted by the original BBBC048 authors, fluorescence signal can bleed into brightfield/darkfield channels; results do not prove performance on genuinely unstained live cells.
2. **Offline images only:** Adaptive gating estimates *computational feature-extraction and inference savings*, not physical image-acquisition or microfluidic sorting speedups.
3. **Extreme rare-class variance:** With only **3 `Anaphase`**, **5 `Telophase`**, and **14 `Metaphase`** test cells, single-cell misclassifications shift rare-class recall dramatically.

## Reproducibility

```bash
# 1. Run unit tests (alignment, zero-escalation fallback, matched-budget Strategy E)
python -m unittest discover -s tests -v

# 2. Extract features from extracted BBBC048 CellCycle images and run Strategies A-E
python scripts/run_experiments.py --max-escalation 0.5 --seed 42

# 3. Regenerate polished publication figures from cached features
python scripts/plot_results.py
```

## References

1. Eulenberg, P., Köhler, N., Blasi, T., et al. (2017). *Reconstructing cell cycle and disease progression using deep learning*. *Nature Communications*, 8, 463.
2. Broad Bioimage Benchmark Collection — **BBBC048**: [https://bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048).
