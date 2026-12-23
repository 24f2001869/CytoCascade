"""Train lightweight BF-only, DF-only, and Dual-Stream CNNs on BBBC048.

Evaluates:
  - Channel ablations: A (Ch3 BF-only), B (Ch6 DF-only), C (Dual-Stream BF+DF).
  - Post-hoc Temperature Scaling (validation-fit) calibration audit (ECE & Brier).
  - Dynamic confidence-gated routing: D (calibrated BF CNN -> Dual-Stream) vs.
    E (matched-budget random routing).
  - Optional ONNX export for edge/CPU deployment verification.

Ch4 (DNA fluorescence stain) is strictly excluded.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cnn import (  # noqa: E402
    CellCycleDataset,
    DualStreamCycleNet,
    SingleStreamCycleNet,
    compute_tempered_class_weights,
    fit_temperature,
    softmax_np,
)
from src.gating import multiclass_brier, multiclass_ece, select_threshold_on_validation  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
IMG_ROOT = RAW_DIR / "CellCycle" / "CellCycle"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

CLASS_ORDER = ["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}


def load_paired_images(img_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Ch3 (BF) and Ch6 (DF/SSC) paired images aligned by cell ID."""
    grouped: Dict[tuple[str, str], Dict[str, str]] = defaultdict(dict)
    for line in (RAW_DIR / "Ground_truth.lst").read_text(encoding="utf-8").strip().splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        rel = parts[2].strip().lstrip("./")
        cls_name = rel.split("/")[0]
        fname = rel.split("/")[-1]
        cell_id = fname.split("_")[0]
        ch = fname.split("_")[1].split(".")[0]
        grouped[(cls_name, cell_id)][ch] = rel

    bf_list, df_list, y_list = [], [], []
    for (cls_name, _), ch_map in sorted(grouped.items()):
        if "Ch3" not in ch_map or "Ch6" not in ch_map or cls_name not in CLASS_TO_IDX:
            continue
        bf = cv2.imread(str(IMG_ROOT / ch_map["Ch3"]), cv2.IMREAD_GRAYSCALE)
        df = cv2.imread(str(IMG_ROOT / ch_map["Ch6"]), cv2.IMREAD_GRAYSCALE)
        if bf is None or df is None:
            continue
        if bf.shape != (img_size, img_size):
            bf = cv2.resize(bf, (img_size, img_size), interpolation=cv2.INTER_AREA)
        if df.shape != (img_size, img_size):
            df = cv2.resize(df, (img_size, img_size), interpolation=cv2.INTER_AREA)
        bf_list.append(bf)
        df_list.append(df)
        y_list.append(CLASS_TO_IDX[cls_name])

    # Normalize to [0, 1] globally (preserves relative intensity across cells!)
    bf_arr = np.stack(bf_list, axis=0).astype(np.float32) / 255.0
    df_arr = np.stack(df_list, axis=0).astype(np.float32) / 255.0
    y_arr = np.asarray(y_list, dtype=np.int64)
    return bf_arr, df_arr, y_arr


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    mode: str,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    model.eval()
    logits_all: List[np.ndarray] = []
    t0 = time.perf_counter()
    n_seen = 0
    for bf, df, _ in loader:
        bf, df = bf.to(device), df.to(device)
        if mode == "bf":
            out = model(bf)
        elif mode == "df":
            out = model(df)
        else:
            out = model(bf, df)
        logits_all.append(out.cpu().numpy())
        n_seen += len(bf)
    elapsed = time.perf_counter() - t0
    ms_per_cell = (elapsed / max(n_seen, 1)) * 1000.0
    return np.concatenate(logits_all, axis=0), ms_per_cell


def train_one_model(
    model: nn.Module,
    mode: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for bf, df, y in train_loader:
            bf, df, y = bf.to(device), df.to(device), y.to(device)
            optimizer.zero_grad()
            if mode == "bf":
                out = model(bf)
            elif mode == "df":
                out = model(df)
            else:
                out = model(bf, df)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_logits, _ = predict_logits(model, val_loader, mode, device)
        val_pred = val_logits.argmax(axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        avg_loss = total_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_f1})
        print(f"  [{mode:4s}] Epoch {epoch:2d}/{epochs} | loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def plot_training_curves(histories: Dict[str, List[Dict[str, float]]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=200)
    labels = {"bf": "BF-only CNN (Ch3)", "df": "DF-only CNN (Ch6)", "both": "Dual-Stream CNN (Ch3+Ch6)"}
    colors = {"bf": "#1f77b4", "df": "#ff7f0e", "both": "#2ca02c"}

    for key, hist in histories.items():
        ep = [h["epoch"] for h in hist]
        ax1.plot(ep, [h["train_loss"] for h in hist], marker="o", ms=3.5, lw=1.6, label=labels[key], color=colors[key])
        ax2.plot(ep, [h["val_macro_f1"] for h in hist], marker="o", ms=3.5, lw=1.6, label=labels[key], color=colors[key])

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weighted Cross-Entropy Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, frameon=True)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Macro-F1")
    ax2.set_title("Validation Macro-F1 (7 Classes)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_training_curves.png")
    plt.close(fig)


def plot_reliability(y_true: np.ndarray, proba_uncal: np.ndarray, proba_cal: np.ndarray, classes: np.ndarray, ece_raw: float, ece_cal: float, temp: float) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=200)
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")

    for proba, label, color in [
        (proba_uncal, f"Uncalibrated (T=1.00, ECE={ece_raw:.3f})", "#d62728"),
        (proba_cal, f"Temp-scaled (T={temp:.2f}, ECE={ece_cal:.3f})", "#1f77b4"),
    ]:
        conf = proba.max(axis=1)
        pred = classes[proba.argmax(axis=1)]
        correct = (pred == y_true).astype(float)
        bins = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if mask.sum() >= 10:
                xs.append(conf[mask].mean())
                ys.append(correct[mask].mean())
        ax.plot(xs, ys, marker="o", lw=1.8, color=color, label=label)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability Diagram — Dual-Stream CNN (Test Set)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_calibration_reliability.png")
    plt.close(fig)


def plot_ablation_comparison(cnn_df: pd.DataFrame) -> None:
    classical_path = TABLES_DIR / "strategy_summary.csv"
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    colors = {
        "A_bf_only": "#1f77b4",
        "B_df_only": "#ff7f0e",
        "C_both_always": "#2ca02c",
        "D_confidence_gated": "#d62728",
        "E_random_matched_budget": "#9467bd",
    }

    for _, row in cnn_df.iterrows():
        ax.scatter(
            row["escalation_rate"] * 100.0,
            row["macro_f1"],
            s=115,
            marker="^",
            color=colors[row["strategy"]],
            edgecolors="black",
            linewidths=0.5,
            label=f"CNN · {row['strategy']}",
        )

    if classical_path.exists():
        cl = pd.read_csv(classical_path)
        cl = cl[cl["classifier"] == "logistic_regression"]
        for _, row in cl.iterrows():
            ax.scatter(
                row["escalation_rate"] * 100.0,
                row["macro_f1"],
                s=80,
                marker="o",
                color=colors[row["strategy"]],
                alpha=0.55,
                edgecolors="white",
                linewidths=0.5,
                label=f"LogReg · {row['strategy']}",
            )

    ax.set_xlabel("Darkfield (Ch6) escalation rate (%)")
    ax.set_ylabel("Macro-F1 score (test set)")
    ax.set_title("Classical vs. Dual-Stream CNN — Accuracy vs. Channel Budget (BBBC048)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_ablation_and_gating.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_ORDER)), normalize="true")
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title("Normalized Confusion Matrix — Dual-Stream CNN (Strategy C)", pad=12, fontsize=11)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--max-escalation", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Loading paired Ch3 (BF) and Ch6 (DF/SSC) images (Ch4 excluded)...")

    bf_all, df_all, y_all = load_paired_images(img_size=64)
    print(f"Loaded {len(y_all):,} cells | BF shape={bf_all.shape} | DF shape={df_all.shape}")

    idx_trval, idx_te = train_test_split(np.arange(len(y_all)), test_size=0.20, stratify=y_all, random_state=args.seed)
    idx_tr, idx_val = train_test_split(idx_trval, test_size=0.25, stratify=y_all[idx_trval], random_state=args.seed)

    tr_ds = CellCycleDataset(bf_all[idx_tr], df_all[idx_tr], y_all[idx_tr], augment=True, seed=args.seed)
    val_ds = CellCycleDataset(bf_all[idx_val], df_all[idx_val], y_all[idx_val], augment=False)
    te_ds = CellCycleDataset(bf_all[idx_te], df_all[idx_te], y_all[idx_te], augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=0)

    weights = compute_tempered_class_weights(y_all[idx_tr], n_classes=len(CLASS_ORDER), power=0.5)
    print("Tempered class weights:", {c: round(float(w), 2) for c, w in zip(CLASS_ORDER, weights)})

    histories: Dict[str, List[Dict[str, float]]] = {}
    models: Dict[str, nn.Module] = {}

    for mode, model in [
        ("bf", SingleStreamCycleNet(n_classes=len(CLASS_ORDER))),
        ("df", SingleStreamCycleNet(n_classes=len(CLASS_ORDER))),
        ("both", DualStreamCycleNet(n_classes=len(CLASS_ORDER))),
    ]:
        print(f"\nTraining {mode} CNN ({sum(p.numel() for p in model.parameters()):,} params)...")
        trained, hist = train_one_model(
            model, mode, tr_loader, val_loader, y_all[idx_val], weights, args.epochs, args.lr, device
        )
        models[mode] = trained
        histories[mode] = hist

    plot_training_curves(histories)

    # Validation & test logits
    classes = np.arange(len(CLASS_ORDER))
    val_logits_bf, _ = predict_logits(models["bf"], val_loader, "bf", device)
    val_logits_both, _ = predict_logits(models["both"], val_loader, "both", device)

    te_logits_bf, ms_bf = predict_logits(models["bf"], te_loader, "bf", device)
    te_logits_df, ms_df = predict_logits(models["df"], te_loader, "df", device)
    te_logits_both, ms_both = predict_logits(models["both"], te_loader, "both", device)

    # Temperature scaling strictly fit on validation set
    t_bf = fit_temperature(val_logits_bf, y_all[idx_val])
    t_both = fit_temperature(val_logits_both, y_all[idx_val])
    val_logits_df, _ = predict_logits(models["df"], val_loader, "df", device)
    t_df = fit_temperature(val_logits_df, y_all[idx_val])

    y_val = y_all[idx_val]
    y_te = y_all[idx_te]

    bf_val_cal = softmax_np(val_logits_bf, t_bf)
    both_val_cal = softmax_np(val_logits_both, t_both)

    tau = select_threshold_on_validation(
        bf_val_cal,
        bf_val_cal.argmax(axis=1),
        both_val_cal.argmax(axis=1),
        y_val,
        max_escalation=args.max_escalation,
    )

    bf_te_raw = softmax_np(te_logits_bf, 1.0)
    bf_te_cal = softmax_np(te_logits_bf, t_bf)
    df_te_cal = softmax_np(te_logits_df, t_df)
    both_te_raw = softmax_np(te_logits_both, 1.0)
    both_te_cal = softmax_np(te_logits_both, t_both)

    ece_both_raw = multiclass_ece(y_te, both_te_raw, classes)
    ece_both_cal = multiclass_ece(y_te, both_te_cal, classes)
    plot_reliability(y_te, both_te_raw, both_te_cal, classes, ece_both_raw, ece_both_cal, t_both)

    # Strategy D: Confidence-gated routing (BF-only -> Dual-Stream)
    esc_mask = bf_te_cal.max(axis=1) < tau
    p_d = bf_te_cal.copy()
    p_d[esc_mask] = both_te_cal[esc_mask]
    esc_rate = float(esc_mask.mean())

    # Strategy E: Matched-budget random routing
    rng = np.random.default_rng(args.seed)
    rand_mask = np.zeros(len(y_te), dtype=bool)
    if int(esc_mask.sum()) > 0:
        rand_mask[rng.choice(len(y_te), size=int(esc_mask.sum()), replace=False)] = True
    p_e = bf_te_cal.copy()
    p_e[rand_mask] = both_te_cal[rand_mask]

    rows = []
    per_class_rows = []
    for name, proba, er, lat, temp, thr in [
        ("A_bf_only", bf_te_cal, 0.0, ms_bf, t_bf, None),
        ("B_df_only", df_te_cal, 1.0, ms_df, t_df, None),
        ("C_both_always", both_te_cal, 1.0, ms_both, t_both, None),
        ("D_confidence_gated", p_d, esc_rate, ms_bf + esc_rate * ms_both, t_bf, float(tau) if np.isfinite(tau) else None),
        ("E_random_matched_budget", p_e, float(rand_mask.mean()), ms_bf + float(rand_mask.mean()) * ms_both, t_bf, None),
    ]:
        pred = proba.argmax(axis=1)
        rows.append(
            {
                "strategy": name,
                "macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
                "escalation_rate": float(er),
                "ms_per_cell": float(lat),
                "temperature": float(temp),
                "threshold": thr,
                "ece": multiclass_ece(y_te, proba, classes),
                "brier": multiclass_brier(y_te, proba, classes),
            }
        )
        recs = recall_score(y_te, pred, labels=classes, average=None, zero_division=0)
        for c_idx, c_name in enumerate(CLASS_ORDER):
            per_class_rows.append(
                {
                    "strategy": name,
                    "class": c_name,
                    "support": int((y_te == c_idx).sum()),
                    "recall": float(recs[c_idx]),
                }
            )

    summary_df = pd.DataFrame(rows)
    per_class_df = pd.DataFrame(per_class_rows)
    summary_df.to_csv(TABLES_DIR / "cnn_strategy_summary.csv", index=False)
    per_class_df.to_csv(TABLES_DIR / "cnn_per_class_recall.csv", index=False)

    plot_ablation_comparison(summary_df)
    plot_confusion(y_te, both_te_cal.argmax(axis=1))

    # Optional ONNX export for deployment verification
    onnx_dir = REPO_ROOT / "models"
    onnx_dir.mkdir(exist_ok=True)
    try:
        dummy_bf = torch.randn(1, 1, 64, 64)
        dummy_df = torch.randn(1, 1, 64, 64)
        onnx_path = onnx_dir / "dual_stream_cycle.onnx"
        torch.onnx.export(
            models["both"].cpu().eval(),
            (dummy_bf, dummy_df),
            str(onnx_path),
            input_names=["brightfield_ch3", "darkfield_ch6"],
            output_names=["logits"],
            dynamic_axes={"brightfield_ch3": {0: "batch"}, "darkfield_ch6": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        print(f"\nExported ONNX model: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    except Exception as exc:
        print(f"\n[WARN] ONNX export skipped: {exc}")

    print("\n=== Dual-Stream CNN Calibration & Strategy A–E Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nDual-Stream Calibration: raw ECE={ece_both_raw:.4f} -> temp-scaled ECE={ece_both_cal:.4f} (T={t_both:.3f})")


if __name__ == "__main__":
    main()
