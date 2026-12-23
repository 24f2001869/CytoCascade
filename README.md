# gated-cytometry

**Confidence-Aware Optical Channel Fusion for Efficient Single-Cell Cycle Phenotyping**

## Research Question

> Does processing additional darkfield optical information improve single-cell cycle classification sufficiently to justify its extra computational cost—especially for uncommon cell-cycle stages—and can confidence-based gating capture most of that gain selectively?

Because brightfield and darkfield cell-cycle classification has already been demonstrated in the literature, this preliminary study focuses on the narrower **accuracy vs. rare-class recall vs. computational cost** trade-off using interpretable classical image features on CPU.

## Status

Scaffolding, feature extraction, and confidence-gating evaluation code are in place. The raw BBBC048 archive must be downloaded and verified locally (`python scripts/check_data.py`) before running experiments. No benchmark numbers are claimed prior to dataset inspection.

## Dataset

### Broad Bioimage Benchmark Collection — BBBC048
- **Official Page:** [https://bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048)
- **Archive URL:** `https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip` (~1.5 GB)
- **Contents:** 32,266 fixed Jurkat single-cell images across 7 cell-cycle stages acquired on an ImageStream system
- **License:** CC BY-NC-SA 3.0
- **Original Publication:** Eulenberg et al., *Nature Communications* (2017)

## Scope & Methodology

### Interpretable Optical Features (No GPU Required)
- **Intensity & contrast:** mean, std, min, max, median, interquartile range
- **Morphology:** projected area, circularity, aspect ratio, eccentricity, solidity
- **Texture & structure:** gradient magnitude summary, local intensity heterogeneity, Histogram of Oriented Gradients (HOG) summary

### Four Evaluated Strategies
| Strategy | Description |
| --- | --- |
| **A** | Brightfield (BF) features only |
| **B** | Darkfield (DF) features only |
| **C** | Both BF and DF features for every cell |
| **D** | BF first; invoke DF + fused model only when BF prediction confidence falls below threshold $\tau$ |

- **Classifiers:** `LogisticRegression` (with standardization) and `RandomForestClassifier`
- **Leakage control:** Confidence threshold $\tau$ is tuned strictly on the validation split and frozen before final test-set evaluation.
- **Metrics:** macro-F1, per-class recall (highlighting rare mitotic stages), mean inference latency per cell, and escalation fraction (percentage of cells routed to darkfield).

### Intentionally Out of Scope (Initial Phase)
- Custom deep neural networks / GPU training
- Physical microfluidic sorting claims
- Full-stack web UI, database, or cloud deployment

## Repository Structure

```text
gated-cytometry/
├── data/
│   ├── raw/          # Place extracted BBBC048 archive here (gitignored)
│   └── processed/    # Extracted feature tables (gitignored)
├── notebooks/        # Exploratory analysis and trade-off plots
├── results/
│   ├── figures/      # Accuracy-vs-compute Pareto curves and confusion matrices
│   └── tables/       # Strategy A/B/C/D comparison tables (CSV)
├── scripts/
│   └── check_data.py # Verify BBBC048 download link and inspect local files
├── src/
│   ├── __init__.py
│   ├── features.py   # Interpretable BF/DF feature extractor
│   └── gating.py     # Strategies A/B/C/D and validation-tuned gating
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 1. Check upstream BBBC048 archive and inspect data/raw/
python scripts/check_data.py
```

## Key Scientific Limitations

1. **Possible fluorescence bleed-through:** The original BBBC048 authors note potential bleed-through of fluorescence signals into the brightfield and darkfield channels. Results therefore cannot be claimed as validated on genuinely unstained live cells.
2. **Offline images only:** Because images are already acquired, adaptive channel gating measures *potential computational savings* during feature extraction and inference—not proven reductions in physical optical acquisition or sorting time.

## References

1. Eulenberg, P., Köhler, N., Blasi, T., et al. (2017). *Reconstructing cell cycle and disease progression using deep learning*. *Nature Communications*, 8, 463.
2. Broad Bioimage Benchmark Collection, dataset **BBBC048**: [https://bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048).
