"""Build Figure 2 (injection-recovery calibration & completeness) and stage all 4 AJ figures in paper_apogee_nir/figures/."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALIENS = Path("/Users/daviddimond/Documents/Aliens")
OUT_FIG = ALIENS / "paper_apogee_nir" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)


def stage_existing_figures() -> None:
    mapping = {
        ALIENS / "laser/outputs/apogee_deep/apogee_deep_fig1_sky_and_limits.png": OUT_FIG / "fig1_sky_and_limits.png",
        ALIENS / "laser/outputs/apogee/apogee_fig2_forensic_artifacts.png": OUT_FIG / "fig3_forensic_gallery.png",
        ALIENS / "laser/outputs/apogee_deep/apogee_deep_fig2_kepler1498_persistence.png": OUT_FIG / "fig4_kepler1498_persistence.png",
    }
    for src, dst in mapping.items():
        shutil.copy2(src, dst)
        print(f"Staged {dst.name}")


def build_fig2_injection() -> None:
    near = pd.read_csv(ALIENS / "laser/outputs/apogee/apogee_injection_calibration.csv")
    near["tier"] = "Nearby (6–11 pc)"
    deep = pd.read_csv(ALIENS / "laser/outputs/apogee_deep/apogee_deep_injection_calibration.csv")
    deep["tier"] = np.where(deep["sample_tag"] == "CONFIRMED_EXOPLANET", "Kepler/Open-Cluster Hosts (305–853 pc)", "Galactic Center Core (459–1,328 pc)")
    df = pd.concat([near, deep], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)
    plt.subplots_adjust(wspace=0.26)

    # --- Panel A: Recovered Mode 2 Z vs Injected 10 m Tx Power across 6 orders of magnitude ---
    styles = {
        "Nearby (6–11 pc)": ("o", "#1f6feb"),
        "Kepler/Open-Cluster Hosts (305–853 pc)": ("s", "#2da44e"),
        "Galactic Center Core (459–1,328 pc)": ("^", "#d73a49"),
    }
    for tier, (mk, col) in styles.items():
        sub = df[(df["tier"] == tier) & (df["diff_recovered"] == True) & df["diff_z"].notna()]
        ax1.scatter(sub["tx10m_inj_w"], sub["diff_z"], marker=mk, s=42, color=col, alpha=0.88, edgecolors="black", lw=0.45, label=tier)
        # Connect points belonging to the same star & wavelength to display exact Z ~ P_tx linearity!
        for (_, _), grp in sub.groupby(["apogee_id", "wave_A"]):
            g = grp.sort_values("tx10m_inj_w")
            if len(g) >= 2:
                ax1.plot(g["tx10m_inj_w"], g["diff_z"], "-", color=col, alpha=0.35, lw=1.1)

    ax1.axhline(10.0, color="#24292f", ls="--", lw=1.2, label="Detection threshold ($Z = 10$)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Injected 10 m Transmitter Power $P_{\\rm tx}$ (W)", fontsize=10.5)
    ax1.set_ylabel("Recovered Mode 2 Significance $Z_{\\rm diff}$", fontsize=10.5)
    ax1.set_title("A. Raw-Flux Injection Linearity (12 Stars, 120 Trials)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax1.grid(alpha=0.25, which="both")

    # --- Panel B: Empirical Completeness vs Normalized Injected Power (P_tx / P_10sig) ---
    # For each (apogee_id, wave_A) that has >= 1 recovered Mode 2 trial, estimate its exact P_10sig = P_inj * (10 / Z_rec)
    norm_rows = []
    for (aid, wv), grp in df.groupby(["apogee_id", "wave_A"]):
        rec = grp[(grp["diff_recovered"] == True) & grp["diff_z"].notna()]
        if len(rec) == 0:
            continue
        p10_diff = float(np.median(rec["tx10m_inj_w"] * (10.0 / rec["diff_z"])))
        for _, r in grp.iterrows():
            norm_rows.append({
                "ratio_p10": float(r["tx10m_inj_w"]) / p10_diff,
                "diff_rec": bool(r["diff_recovered"]),
                "static_rec": bool(r["static_recovered"]),
            })
    ndf = pd.DataFrame(norm_rows)

    edges = np.array([0.05, 0.25, 0.65, 1.0, 2.5, 8.0, 30.0, 200.0, 1e4])
    mids = np.sqrt(edges[:-1] * edges[1:])
    c_diff, c_stat, e_diff, e_stat = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = ndf[(ndf["ratio_p10"] >= lo) & (ndf["ratio_p10"] < hi)]
        n = len(b)
        if n == 0:
            c_diff.append(np.nan); c_stat.append(np.nan); e_diff.append(0.0); e_stat.append(0.0)
            continue
        pd_val = float(b["diff_rec"].mean())
        ps_val = float(b["static_rec"].mean())
        c_diff.append(pd_val * 100.0)
        c_stat.append(ps_val * 100.0)
        e_diff.append(100.0 * np.sqrt(pd_val * (1 - pd_val) / n + 0.25 / (n**2)))
        e_stat.append(100.0 * np.sqrt(ps_val * (1 - ps_val) / n + 0.25 / (n**2)))

    ax2.errorbar(mids, c_diff, yerr=e_diff, fmt="o-", color="#1f6feb", lw=2.0, ms=6, capsize=3, label="Mode 2 (Differential / Intermittent)")
    ax2.errorbar(mids, c_stat, yerr=e_stat, fmt="s--", color="#8250df", lw=1.8, ms=5.5, capsize=3, label="Mode 1 (Persistent Static; contrast-limited)")
    ax2.axvline(1.0, color="#24292f", ls=":", lw=1.2, label="$P_{\\rm tx} = P_{10\\sigma,\\rm diff}$")
    ax2.set_xscale("log")
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Normalized Injected Power $P_{\\rm tx} / P_{10\\sigma,\\rm diff}$", fontsize=10.5)
    ax2.set_ylabel("End-to-End Pipeline Recovery Completeness (%)", fontsize=10.5)
    ax2.set_title("B. Empirical Pipeline Completeness Curve", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="lower right", frameon=True)
    ax2.grid(alpha=0.25, which="both")

    out_png = OUT_FIG / "fig2_injection_recovery.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out_png} ({len(ndf)} calibrated injection trials)")


if __name__ == "__main__":
    stage_existing_figures()
    build_fig2_injection()
