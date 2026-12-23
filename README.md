# gated-cytometry

**Confidence-Aware Optical Channel Fusion for Efficient Single-Cell Cycle Phenotyping**

## Research Question

> Does processing additional darkfield optical information improve single-cell cycle classification sufficiently to justify its extra computational cost—especially for rare mitotic stages—and does confidence-based gating outperform randomly escalating the same fraction of cells?

## Current Status

- **Methodological fixes complete & unit-tested** (`tests/test_gating.py` — 3/3 passing): explicit cell-ID alignment, raw + normalized intensity features, explicit foreground polarity, separate feature-extraction vs. inference timing, zero-escalation fallback, per-class recall & support reporting, ECE/Brier calibration audit, and **Strategy E** matched-budget random baseline.
- **Label audit complete:** Verified `Ground_truth.lst` downloaded from Broad Institute (**96,798 lines = 32,266 cells × 3 channels**: `Ch3`, `Ch4`, `Ch6`).
- **Image archive:** `BBBC048v1.zip` (~1.5 GB) download is pending completion; **no classification metrics are reported yet**.

## Verified Dataset & Class Imbalance (`Ground_truth.lst`)

- **Source:** Broad Bioimage Benchmark Collection, [BBBC048](https://bbbc.broadinstitute.org/BBBC048) (CC BY-NC-SA 3.0)
- **Original Study:** Eulenberg et al., *Nature Communications* **8**, 463 (2017)
- **Channels verified:** `Ch3` (32,266), `Ch4` (32,266), `Ch6` (32,266)

| Cell-Cycle Stage | Cell Count | Share (%) |
| --- | ---: | ---: |
| `G1` | 14,333 | 44.42% |
| `S` | 8,616 | 26.70% |
| `G2` | 8,601 | 26.66% |
| `Prophase` | 606 | 1.88% |
| `Metaphase` | 68 | 0.21% |
| `Telophase` | 27 | 0.08% |
| `Anaphase` | 15 | 0.05% |
| **Total** | **32,266** | **100.00%** |

Because `Anaphase` has only 15 cells total (~3 in a 20% test split), per-class recall must always be reported alongside raw support counts.

## Evaluated Strategies (A–E)

| Strategy | Method |
| --- | --- |
| **A** | Brightfield (`Ch3`) features only |
| **B** | Darkfield (`Ch6`) features only |
| **C** | Both channels always |
| **D** | Confidence-gated DF escalation (threshold tuned strictly on validation data, with zero-escalation fallback) |
| **E** | Matched-budget random DF escalation (exact same escalation fraction as Strategy D) |

## Key Limitations

1. **Possible fluorescence bleed-through:** The original BBBC048 authors note potential fluorescence bleed-through into brightfield and darkfield channels. Results cannot be claimed as validated on genuinely unstained live cells.
2. **Offline images:** Adaptive channel selection evaluates *potential computational savings*, not physical image-acquisition or cell-sorting speedups.
3. **Extreme rare-class counts:** With only 15 `Anaphase` and 27 `Telophase` cells, test-set variance for mitotic stages is inherently high.

## Reproducibility

```bash
# 1. Verify upstream URLs and local archive status
python scripts/check_data.py

# 2. Run unit tests (alignment, zero-escalation fallback, matched-budget Strategy E)
python -m unittest discover -s tests -v

# 3. Extract features and run Strategies A-E once BBBC048v1.zip is extracted in data/raw/
python scripts/run_experiments.py
```

## References

1. Eulenberg, P., Köhler, N., Blasi, T., et al. (2017). *Reconstructing cell cycle and disease progression using deep learning*. *Nature Communications*, 8, 463.
2. Broad Bioimage Benchmark Collection — **BBBC048**: [https://bbbc.broadinstitute.org/BBBC048](https://bbbc.broadinstitute.org/BBBC048).
