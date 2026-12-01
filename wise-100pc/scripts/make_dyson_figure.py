"""Generate Track B publication-grade 3-panel figure: SED residuals, vetted excess anatomy, and Dyson gamma limits."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_dyson")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ART = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")


def main() -> None:
    df = pd.read_parquet(OUT / "fgk_100pc_sed_scored.parquet")
    vet = pd.read_parquet(OUT / "dyson_candidates_vetted.parquet")
    meta = json.loads((OUT / "dyson_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.30)

    # --- Panel A: W3 (12 um) vs W4 (22 um) Neural SED Excess across 25,153 100 pc FGK Stars ---
    ax = axes[0]
    w4ok = df["w4_clean"].to_numpy(bool)
    sub = df[w4ok]
    ax.hexbin(sub["ex_w3_mag"], sub["ex_w4_mag"], gridsize=65, bins="log", cmap="Blues", mincnt=1, extent=(-0.4, 2.8, -0.6, 6.0))

    # Color-code the 28 vetted dyson_z >= 5 stars by forensic category!
    ttauri_ids = {4045698423617983488, 5401795662560500352, 5209023133585929984}
    heph_ids = {2315189034144182400, 4824320438981225856}
    v_w4 = vet[vet["ex_w4_mag"].notna()].copy()

    m_tt = v_w4["source_id"].isin(ttauri_ids)
    m_plane = (~m_tt) & (v_w4["b"].abs() < 10.0)
    m_cold = (~m_tt) & (~m_plane) & (v_w4["z_w3"] < 3.0)
    m_warm = (~m_tt) & (~m_plane) & (~m_cold)

    ax.scatter(v_w4.loc[m_tt, "ex_w3_mag"], v_w4.loc[m_tt, "ex_w4_mag"], s=75, c="#d73a49", marker="*", edgecolors="black", lw=0.6, zorder=6, label="Known T Tauri disks (TW Hya, V4046 Sgr, MP Mus)")
    ax.scatter(v_w4.loc[m_plane, "ex_w3_mag"], v_w4.loc[m_plane, "ex_w4_mag"], s=36, c="#bf8700", marker="^", edgecolors="black", lw=0.5, zorder=5, label="Galactic-plane $|b|<10^\\circ$ cirrus/PAH")
    ax.scatter(v_w4.loc[m_cold, "ex_w3_mag"], v_w4.loc[m_cold, "ex_w4_mag"], s=36, c="#2da44e", marker="s", edgecolors="black", lw=0.5, zorder=5, label="Cold $120\\text{--}130$ K W4-only Kuiper belts")
    ax.scatter(v_w4.loc[m_warm, "ex_w3_mag"], v_w4.loc[m_warm, "ex_w4_mag"], s=45, c="#8250df", marker="o", edgecolors="black", lw=0.6, zorder=6, label="High-$|b|$ warm excesses (incl. Hephaistos II)")

    ax.annotate("TW Hya", (2.58, 5.65), xytext=(2.18, 4.85), fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#24292f"))
    ax.annotate("V4046 Sgr", (2.14, 5.11), xytext=(1.25, 4.25), fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#24292f"))
    ax.annotate("Hephaistos II\n(JWST target)", (0.47, 1.13), xytext=(0.95, 0.45), fontsize=7.6,
                arrowprops=dict(arrowstyle="->", color="#5a32a3"), bbox=dict(boxstyle="round,pad=0.2", fc="#f5f0ff", ec="#8250df"))

    ax.axvline(0.0, color="#6e7781", ls=":", lw=0.9)
    ax.axhline(0.0, color="#6e7781", ls=":", lw=0.9)
    ax.set_xlabel("W3 (12 $\\mu$m) Excess (mag, Neural Photosphere $-$ Obs)", fontsize=9.8)
    ax.set_ylabel("W4 (22 $\\mu$m) Excess (mag, Neural Photosphere $-$ Obs)", fontsize=9.8)
    ax.set_title("A. 100 pc FGK Mid-IR Excesses (N = 25,153)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True)
    ax.set_xlim(-0.35, 2.85)
    ax.set_ylim(-0.55, 6.1)
    ax.grid(alpha=0.25)

    # --- Panel B: Galactic Latitude |b| Overdensity Proof of Plane Cirrus ---
    ax = axes[1]
    bins = np.linspace(0, 90, 10)
    # Compare |b| distribution of all 25,153 stars vs the 25 non-T-Tauri excess stars!
    non_tt = vet[~vet["source_id"].isin(ttauri_ids)]
    bg_hist, _ = np.histogram(df["b"].abs(), bins=bins, density=True)
    ex_hist, _ = np.histogram(non_tt["b"].abs(), bins=bins, density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax.bar(centers - 1.8, bg_hist * 1000, width=3.6, color="#afb8c1", alpha=0.85, edgecolor="#57606a", lw=0.6, label="All 25,153 100 pc FGK stars")
    ax.bar(centers + 1.8, ex_hist * 1000, width=3.6, color="#d73a49", alpha=0.85, edgecolor="#24292f", lw=0.6, label=f"25 non-T-Tauri excesses ($Z \\geq 5$)")
    ax.axvline(10.0, color="#24292f", ls="--", lw=1.2)
    ax.text(13.0, max(ex_hist * 1000) * 0.85, "44% of excesses sit at\n$|b| < 5^\\circ$ (~5x ISM\ncirrus/PAH overdensity!)",
            fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8c5", ec="#d4a72c"))
    ax.set_xlabel("Galactic Latitude $|b|$ (deg)", fontsize=10)
    ax.set_ylabel("Normalized Probability Density ($\\times 10^3$)", fontsize=10)
    ax.set_title("B. Galactic-Plane Cirrus Contamination Proof", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Calibrated 5-sigma Dyson Covering-Fraction Limits vs T_waste ---
    ax = axes[2]
    lim = meta["gamma_5sig_limits"]
    ts = np.array(sorted(float(k) for k in lim.keys()))
    med = np.array([lim[str(int(t))]["median_gamma_5sig"] for t in ts])
    p10 = np.array([lim[str(int(t))]["p10_gamma_5sig"] for t in ts])
    p90 = np.array([lim[str(int(t))]["p90_gamma_5sig"] for t in ts])

    ax.fill_between(ts, p10 * 100, p90 * 100, color="#1f6feb", alpha=0.22, label="10th–90th percentile across 100 pc sample")
    ax.plot(ts, med * 100, "o-", color="#1f6feb", lw=2.2, ms=5.5, label="Median $5\\sigma$ detectable Dyson $\\gamma(T_w)$")

    # Overplot our 3 T Tauri disks & high-|b| warm excesses
    ax.scatter(vet.loc[vet["source_id"].isin(ttauri_ids), "dyson_t_k"], vet.loc[vet["source_id"].isin(ttauri_ids), "dyson_gamma"] * 100,
               s=85, c="#d73a49", marker="*", edgecolors="black", lw=0.6, zorder=6, label="3 T Tauri disks ($\\gamma = 5\\text{--}7\\%$)")
    warm_hi = vet[(~vet["source_id"].isin(ttauri_ids)) & (vet["b"].abs() >= 10.0) & (vet["z_w3"] >= 3.0) & (vet["source_id"] != 6330650681838332032)]
    ax.scatter(warm_hi["dyson_t_k"].clip(upper=610), warm_hi["dyson_gamma"] * 100,
               s=42, c="#8250df", edgecolors="black", lw=0.6, zorder=6, label=f"{len(warm_hi)} high-$|b|$ warm excesses ($\\gamma \\leq 0.62\\%$)")

    ax.axhline(1.0, color="#cf222e", ls="--", lw=1.2)
    ax.text(160, 1.18, "0 mature FGK stars $\\geq 1\\%$ (95% CL $< 1.2\\times 10^{-4}$)", fontsize=8.0, color="#cf222e", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlabel("Waste-Heat Blackbody Temperature $T_{\\rm waste}$ (K)", fontsize=10)
    ax.set_ylabel("Dyson Covering Fraction $\\gamma = L_{\\rm IR}/L_*$ (%)", fontsize=10)
    ax.set_title("C. Calibrated 100 pc Dyson-Swarm Limits", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True)
    ax.set_xlim(130, 635)
    ax.set_ylim(0.008, 15.0)
    ax.grid(alpha=0.25, which="both")

    out_png = OUT / "dyson_ir_fig1_sed_and_limits.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART / out_png.name)
    print(f"Saved {out_png} and copied to {ART}")


if __name__ == "__main__":
    main()
