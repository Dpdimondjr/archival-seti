"""Generate Track A publication-grade figure: PyTorch chemical-manifold training, 4-class benchmark, and real-sky audit."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_manifold")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "deep_manifold"
ART = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")


def main() -> None:
    meta = json.loads((OUT / "benchmark_results.json").read_text())
    sc = pd.read_parquet(OUT / "fgk_manifold_scores.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.30)

    # --- Panel A: 4-Class Injection-Recovery ROC-AUC Comparison ---
    ax = axes[0]
    bench = meta["injection_benchmark"]
    scens = ["fissile_heavy_ratio", "tc_engulfment", "single_elem_spike", "odd_even_z_break"]
    slabels = ["Fissile/Heavy\nRatio Break", "Subtle $T_c$\nEngulfment", "Single-Element\nSpike (+0.32)", "Odd-Even Z\nViolation"]
    models = [
        ("MaskedChemAE_top3", "MaskedChemAE (PyTorch)", "#1f6feb"),
        ("ChemCVAE_elbo", "ChemCVAE (PyTorch)", "#8250df"),
        ("Ridge_LOO_chi2", "Linear Ridge LOO", "#2da44e"),
        ("IsolationForest", "Isolation Forest", "#bf8700"),
        ("Baseline_1D_Z2", "1D Z-Score Baseline", "#6e7781"),
    ]
    x = np.arange(len(scens))
    w = 0.155
    for k, (mkey, mlabel, col) in enumerate(models):
        vals = [bench[s][mkey]["roc_auc"] for s in scens]
        ax.bar(x + (k - 2) * w, vals, width=w, color=col, alpha=0.9, edgecolor="white", lw=0.5, label=mlabel)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=8.8)
    ax.set_ylim(0.55, 1.03)
    ax.set_ylabel("Held-Out Test ROC-AUC (N = 25,368)", fontsize=10)
    ax.set_title("A. 4-Class Injection-Recovery Benchmark", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: Real-Sky 169,111 FGK Dwarfs: |top1_z| vs |top2_z| (Glitches vs Multi-Element) ---
    ax = axes[1]
    rich = sc[sc["n_obs_elem"] >= 14].copy()
    t1 = rich["top1_z"].abs().to_numpy(float)
    t2 = rich["top2_z"].abs().to_numpy(float)
    ok = np.isfinite(t1) & np.isfinite(t2)
    hb = ax.hexbin(t1[ok], t2[ok], gridsize=55, bins="log", cmap="Blues", mincnt=1, extent=(0, 18, 0, 7.5))
    # Highlight single-line glitch box & multi-element box
    ax.axvline(8.0, color="#d73a49", ls="--", lw=1.1, alpha=0.8)
    ax.axhline(4.5, color="#8250df", ls="--", lw=1.1, alpha=0.8)
    gl = (t1 >= 8.0) & (t2 < 3.0)
    mu = (t2 >= 4.5)
    ax.scatter(t1[mu], t2[mu], s=26, c="#8250df", edgecolors="black", lw=0.5, zorder=5, label=f"Multi-element $|Z_2|\\geq 4.5$ (N={int(mu.sum())})")
    ax.text(12.8, 1.4, f"Unflagged single-line\nCCD/telluric glitches\n(N={int(gl.sum())}: K, Mg, O, Al)",
            ha="center", va="center", fontsize=8.0, color="#cf222e",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ffebe9", ec="#cf222e", alpha=0.9))
    ax.text(13.2, 6.1, "0 unexplained exotic\nmulti-element stars", ha="center", va="center", fontsize=8.0,
            color="#5a32a3", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#8250df", alpha=0.9))
    ax.set_xlabel("Largest LOO Element Residual $|Z_1|$ ($\\sigma$)", fontsize=10)
    ax.set_ylabel("2nd-Largest LOO Element Residual $|Z_2|$ ($\\sigma$)", fontsize=10)
    ax.set_title("B. Real-Sky Forensic Separation (169k Dwarfs)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.set_xlim(0, 18.5)
    ax.set_ylim(0, 7.5)
    ax.grid(alpha=0.25)

    # --- Panel C: Self-Supervised Training Convergence (MaskedChemAE) ---
    ax = axes[2]
    hist = pd.DataFrame(meta["ae_history"])
    ax.plot(hist["epoch"], hist["train_loss"], "-", color="#1f6feb", lw=2.0, label="Train Masked NLL Loss")
    ax.plot(hist["epoch"], hist["val_masked_nll"], "-", color="#d73a49", lw=2.0, label="Val Masked-Element NLL")
    ax2 = ax.twinx()
    ax2.plot(hist["epoch"], hist["val_masked_rmse_sig"], "--", color="#2da44e", lw=1.8, label="Val Masked RMSE ($\\sigma$)")
    ax.set_xlabel("Training Epoch (118,377 Stars, 19 Elements)", fontsize=10)
    ax.set_ylabel("Heteroscedastic Gaussian NLL", fontsize=10)
    ax2.set_ylabel("Held-Out Masked Prediction RMSE ($\\sigma$)", fontsize=10, color="#2da44e")
    ax.set_title("C. MaskedChemAE Learning Curve", fontsize=11, fontweight="bold")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    out_png = OUT / "deep_manifold_fig1_benchmark_and_anomalies.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART / out_png.name)
    print(f"Saved {out_png} and copied to {ART}")


if __name__ == "__main__":
    main()
