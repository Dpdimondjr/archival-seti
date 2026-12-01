"""Generate publication-quality figures for the APOGEE DR17 Deep High-Value Near-IR Survey
(Confirmed Exoplanet Hosts + Galactic Center Core + Inner Galaxy + Kepler/K2 Deep)."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART_DIR = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")
DEEP_DIR = Path("outputs/apogee_deep")
NEAR_DIR = Path("outputs/apogee")


def make_fig1_sky_and_deep_limits() -> None:
    td = pd.read_parquet(DEEP_DIR / "targets_deep.parquet")
    cal_near = pd.read_csv(NEAR_DIR / "apogee_injection_calibration.csv")
    cal_deep = pd.read_csv(DEEP_DIR / "apogee_deep_injection_calibration.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Galactic (l, b) distribution of all 7,050 deep high-value targets (l wrapped to [-180, 180])
    glon = ((td["glon"].values + 180.0) % 360.0) - 180.0
    glat = td["glat"].values

    styles = [
        ("KEPLER_K2_DEEP", "#1f77b4", 7, 0.55, "Kepler/K2 Deep (2,716 stars | 35,461 visits)"),
        ("INNER_GALAXY", "#ff7f0e", 7, 0.50, "Inner Galaxy |l|≤15° (2,662 stars | 10,105 visits)"),
        ("GC_CORE", "#d62728", 12, 0.80, "Galactic Center Core |l|≤3° (821 stars | 3,582 visits)"),
        ("CONFIRMED_EXOPLANET", "#2ca02c", 18, 0.90, "Confirmed Exoplanet Hosts (851 stars | 14,460 visits)"),
    ]
    for tag, col, sz, alp, lbl in styles:
        m = td["sample_tag"].values == tag
        ax1.scatter(glon[m], glat[m], s=sz, c=col, alpha=alp, label=lbl, edgecolors="none", rasterized=True)

    ax1.axhline(0.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax1.axvline(0.0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax1.set_xlim(180, -180)
    ax1.set_ylim(-85, 85)
    ax1.set_xlabel("Galactic Longitude $l$ (deg)", fontsize=11)
    ax1.set_ylabel("Galactic Latitude $b$ (deg)", fontsize=11)
    ax1.set_title(
        "APOGEE DR17 Deep High-Value Target Map\n(7,050 unique stars | 63,608 visits | 1.51–1.70 µm)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.grid(alpha=0.22)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92, markerscale=1.4)

    # Panel B: Calibrated 1550 nm 10-sigma Sensitivity Limits from 6 pc to 10 kpc!
    def _extract_10sig(df: pd.DataFrame, col_rec: str, col_z: str) -> pd.DataFrame:
        rec = df[df[col_rec] == True].copy()
        rec["tx10m_10sig_w"] = rec["tx10m_inj_w"] * (10.0 / rec[col_z])
        rec["eirp_10sig_w"] = rec["eirp_inj_w"] * (10.0 / rec[col_z])
        return rec.groupby(["apogee_id", "dist_pc", "wave_A"])[["tx10m_10sig_w", "eirp_10sig_w"]].median().reset_index()

    lim_near_d = _extract_10sig(cal_near, "diff_recovered", "diff_z")
    lim_deep_d = _extract_10sig(cal_deep, "diff_recovered", "diff_z")
    all_d = pd.concat([lim_near_d, lim_deep_d], ignore_index=True)

    d_grid = np.geomspace(5.0, 12000.0, 300)
    norm_d = all_d["tx10m_10sig_w"] / ((all_d["dist_pc"] / 10.0) ** 2)
    p20, p50, p80 = np.percentile(norm_d, [15, 50, 85])

    ax2.fill_between(
        d_grid,
        (p20 * (d_grid / 10.0) ** 2) / 1e6,
        (p80 * (d_grid / 10.0) ** 2) / 1e6,
        color="#1f77b4",
        alpha=0.16,
        label="10σ Mode 2 scaling band (15th–85th pct)",
    )
    ax2.plot(
        d_grid,
        (p50 * (d_grid / 10.0) ** 2) / 1e6,
        color="#1f77b4",
        lw=2.1,
        label=f"Median d² scaling (~{p50/1e3:.1f} kW at 10 pc)",
    )
    ax2.scatter(
        lim_near_d["dist_pc"],
        lim_near_d["tx10m_10sig_w"] / 1e6,
        s=50,
        color="#1f77b4",
        edgecolor="black",
        lw=0.7,
        zorder=5,
        label="Track 1 Nearby anchors (6–11 pc)",
    )
    ax2.scatter(
        lim_deep_d["dist_pc"],
        lim_deep_d["tx10m_10sig_w"] / 1e6,
        s=65,
        marker="D",
        color="#d62728",
        edgecolor="black",
        lw=0.7,
        zorder=6,
        label="Track 1 Deep anchors (Kepler + GC, 305–1328 pc)",
    )

    # Vertical reference bands for key populations
    ax2.axvspan(200, 1200, color="#2ca02c", alpha=0.07)
    ax2.text(490, 2.2e-3, "Kepler/K2\nExoplanets", color="#2ca02c", fontsize=8.5, ha="center", fontweight="bold")
    ax2.axvspan(6500, 10000, color="#d62728", alpha=0.07)
    ax2.text(8000, 2.2e-3, "Galactic\nCenter", color="#d62728", fontsize=8.5, ha="center", fontweight="bold")

    # Power benchmarks (MW)
    ax2.axhline(0.1, color="#2ca02c", ls=":", lw=1.3)
    ax2.text(6.0, 0.13, "100 kW fiber laser", color="#2ca02c", fontsize=8.2, ha="left", fontweight="bold")
    ax2.axhline(10.0, color="#ff7f0e", ls=":", lw=1.3)
    ax2.text(6.0, 13.0, "10 MW beaming array", color="#ff7f0e", fontsize=8.2, ha="left", fontweight="bold")
    ax2.axhline(1000.0, color="#9467bd", ls=":", lw=1.3)
    ax2.text(6.0, 1300.0, "1 GW Starshot-class beacon", color="#9467bd", fontsize=8.2, ha="left", fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(5.0, 12000.0)
    ax2.set_ylim(1e-3, 1e6)
    ax2.set_xlabel("Distance (pc)", fontsize=11)
    ax2.set_ylabel("10σ Min. Transmitter Power (MW, 10 m Aperture)", fontsize=11)
    ax2.set_title("Calibrated 1550 nm Sensitivity: Solar Neighborhood → Galactic Center\n(20,674 APOGEE Stars | 126,378 Visits)", fontsize=11.0, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    plt.tight_layout()
    out_p = DEEP_DIR / "apogee_deep_fig1_sky_and_limits.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


def make_fig2_kepler1498_persistence() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: 4 consecutive 500s ap1D exposures of Kepler-1498 (9984-58234-f059, col 924)
    cols = np.arange(-3, 4)
    f65 = np.array([227.0, 202.4, 730.9, 875.3, 629.5, 222.7, 211.8]) / 214.6
    f66 = np.array([186.3, 200.6, 364.6, 405.1, 305.8, 206.9, 201.0]) / 203.7
    f67 = np.array([236.4, 211.8, 307.8, 343.6, 300.3, 237.3, 206.5]) / 220.0
    f68 = np.array([260.4, 262.8, 308.3, 337.7, 336.6, 275.0, 287.5]) / 267.5

    ax1.plot(cols, f65, "o-", color="#d62728", lw=2.3, label="Frame 26720065 (t=0 min, dith=13.0, +308%)")
    ax1.plot(cols, f66, "s-", color="#ff7f0e", lw=2.0, label="Frame 26720066 (t=+8 min, dith=13.5, +99%)")
    ax1.plot(cols, f67, "^-", color="#1f77b4", lw=1.9, label="Frame 26720067 (t=+17 min, dith=13.5, +56%)")
    ax1.plot(cols, f68, "v-", color="#2ca02c", lw=1.8, label="Frame 26720068 (t=+25 min, dith=13.0, +26%)")
    ax1.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax1.set_xlabel("Detector Column Offset from col=924 (ap1D)", fontsize=10.5)
    ax1.set_ylabel("Normalized Flux (F / Continuum)", fontsize=10.5)
    ax1.set_title("Kepler-1498 (9984-58234-f059, 16185.66 Å, mask=0)\nLocked to Fixed Detector col=924 Across Dither Jump", fontsize=10.8, fontweight="bold")
    ax1.set_ylim(0.75, 4.7)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Right: H2RG Charge-Trap Persistence Afterglow Decay Curve
    t_min = np.array([0.0, 8.3, 16.7, 25.0])
    exc_adu = np.array([875.3 - 214.6, 405.1 - 203.7, 343.6 - 220.0, 337.7 - 267.5])
    t_fine = np.linspace(0.0, 27.0, 200)
    # Power-law / charge-trap decay model ~ A / (1 + t/t0)
    model_adu = exc_adu[0] / (1.0 + t_fine / 3.8)

    ax2.plot(t_fine, model_adu, "--", color="#7f7f7f", lw=1.8, label=r"H2RG charge-trap decay $\propto (1 + t/\tau)^{-1}$ ($\tau \approx 3.8$ min)")
    ax2.scatter(t_min, exc_adu, s=90, color="#d62728", edgecolor="black", lw=0.9, zorder=5, label="Measured peak excess (ADU above continuum)")
    for tm, val, pct in zip(t_min, exc_adu, ["+308%", "+99%", "+56%", "+26%"]):
        ax2.annotate(f"{val:.0f} ADU\n({pct})", (tm, val), textcoords="offset points", xytext=(8, 6), fontsize=8.5, fontweight="bold")

    ax2.set_xlabel("Elapsed Time Since Frame 26720065 (minutes)", fontsize=10.5)
    ax2.set_ylabel("Peak Excess Signal at col=924 (ADU)", fontsize=10.5)
    ax2.set_title("Decisive Diagnosis: H2RG Cosmic-Ray Persistence Decay\n(Unflagged Charge-Trap Afterglow Surviving 3/4 ap1D Frames)", fontsize=10.8, fontweight="bold")
    ax2.set_xlim(-1.5, 29.0)
    ax2.set_ylim(0, 780)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    out_p = DEEP_DIR / "apogee_deep_fig2_kepler1498_persistence.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


if __name__ == "__main__":
    make_fig1_sky_and_deep_limits()
    make_fig2_kepler1498_persistence()
