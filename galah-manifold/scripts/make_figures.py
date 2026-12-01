"""Generate publication-grade figures for the GALAH DR4 chemical-twins & heavy-element anomaly report."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_chemtwins")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chemtwins.anomalies import TC_FIT_ELEMENTS, TC_LODDERS_K

OUT = ROOT / "outputs"
ART = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")


def make_fig1() -> Path:
    pairs = pd.read_parquet(OUT / "wide_binaries_all.parquet")
    null = pd.read_parquet(OUT / "wide_binaries_null.parquet")
    emp = json.loads((OUT / "empirical_twin_scatter.json").read_text())
    ab = pd.read_parquet(OUT / "wide_binary_abundances.parquet").set_index("sobject_id")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)
    plt.subplots_adjust(wspace=0.31)

    # --- Panel A: Separation distribution (Observed vs RA-shifted Null) ---
    ax = axes[0]
    bins = np.logspace(2.5, 5.35, 24)
    ax.hist(pairs["sep_au"], bins=bins, color="#1f6feb", alpha=0.82, edgecolor="white", label=f"Observed 6D pairs (N={len(pairs):,})")
    w_null = np.full(len(null), 0.5)  # factor 0.5 corrects A-vs-shifted-A double-counting
    ax.hist(null["sep_au"], bins=bins, weights=w_null, color="#d73a49", alpha=0.75, edgecolor="white", label=f"RA-shifted null (N={0.5*len(null):.1f})")
    ax.axvline(50_000, color="#24292f", ls="--", lw=1.2, label="Bound binary cut (50k AU: 97.3% pure)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Projected Physical Separation $s_\\perp$ (AU)", fontsize=10.5)
    ax.set_ylabel("Pair Count per Log Bin", fontsize=10.5)
    ax.set_title("A. 6D Co-Moving Pairs vs. Empirical Null", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax.grid(alpha=0.25, which="both")

    # --- Panel B: Empirical 1-sigma differential scatter per element ---
    ax = axes[1]
    order = ["ni", "si", "mg", "ca", "ti", "cr", "mn", "al", "na", "y", "ba", "ce", "nd", "la", "zr", "rb"]
    els = [e for e in order if e in emp]
    vals = [emp[e] for e in els]
    colors = ["#2da44e" if e in {"ni", "si", "mg", "ca", "ti", "cr", "mn", "al", "na"} else "#8250df" for e in els]
    x = np.arange(len(els))
    ax.bar(x, vals, color=colors, alpha=0.88, edgecolor="#24292f", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in els], fontsize=9)
    ax.set_ylabel("Empirical $1\\sigma$ Twin Scatter $\\Delta$[X/Fe] (dex)", fontsize=10.5)
    ax.set_title("B. Empirical Twin Scatter (152 Clean Twins)", fontsize=11, fontweight="bold")
    ax.axhline(0.05, color="#2da44e", ls=":", lw=1.1, alpha=0.8)
    ax.axhline(0.115, color="#8250df", ls=":", lw=1.1, alpha=0.8)
    ax.text(0.5, 0.315, "Green: Bulk alpha/Fe-peak (0.029–0.054 dex)\nPurple: Heavy n-capture (Y/Ba: 0.11 dex)", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d0d7de"))
    ax.set_ylim(0, 0.38)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Built-in Astrophysical Control — Planet Engulfment Solar Twin ---
    ax = axes[2]
    r1 = ab.loc[141231004001281]
    r2 = ab.loc[141231004001283]
    tcs, dxh, ex, names = [], [], [], []
    dfe = float(r1["fe_h"] - r2["fe_h"])
    for el in ["o"] + TC_FIT_ELEMENTS + ["ba"]:
        if el == "fe":
            tcs.append(TC_LODDERS_K["fe"])
            dxh.append(dfe)
            ex.append(0.04)
            names.append("Fe")
            continue
        if r1.get(f"flag_{el}_fe", 1) == 0 and r2.get(f"flag_{el}_fe", 1) == 0 and pd.notna(r1[f"{el}_fe"]) and pd.notna(r2[f"{el}_fe"]):
            tcs.append(TC_LODDERS_K[el])
            dxh.append(float((r1[f"{el}_fe"] + r1["fe_h"]) - (r2[f"{el}_fe"] + r2["fe_h"])))
            sig = max(float(np.hypot(r1[f"e_{el}_fe"], r2[f"e_{el}_fe"])), emp.get(el, 0.06))
            ex.append(sig)
            names.append(el.capitalize())
    tcs_a = np.asarray(tcs)
    dxh_a = np.asarray(dxh)
    ex_a = np.asarray(ex)
    ax.errorbar(tcs_a, dxh_a, yerr=ex_a, fmt="o", color="#d73a49", ecolor="#cf222e", capsize=3, ms=5.5, label="Solar twin pair ($\\Delta T_{\\rm eff}=18$ K, $\\Delta$Li=$+0.39$)")
    for xi, yi, nm in zip(tcs_a, dxh_a, names):
        if nm in {"O", "Zn", "Na", "Mn", "Si", "Fe", "Ca", "Ti", "Al", "Ba", "Y"}:
            ax.annotate(nm, (xi, yi), textcoords="offset points", xytext=(4, 5), fontsize=7.8, color="#24292f")
    # Overplot linear fit for Tc >= 700 K
    m_fit = tcs_a >= 700
    coef = np.polyfit(tcs_a[m_fit], dxh_a[m_fit], 1, w=1.0 / ex_a[m_fit])
    xgrid = np.linspace(700, 1750, 50)
    ax.plot(xgrid, np.polyval(coef, xgrid), "--", color="#24292f", lw=1.4, label=f"Fit: $+{coef[0]*1000:.2f}$ dex / 1000 K (engulfment)")
    ax.axhline(0.0, color="#6e7781", ls=":", lw=1.0)
    ax.set_xlabel("50% Condensation Temperature $T_c$ (K, Lodders 2003)", fontsize=10.5)
    ax.set_ylabel("$\\Delta$[X/H] (Star 1 $-$ Star 2, dex)", fontsize=10.5)
    ax.set_title("C. Built-in Control: Engulfment Candidate Twin", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.set_ylim(-0.12, 0.30)
    ax.grid(alpha=0.25)

    out_png = OUT / "galah_fig1_wide_binaries_and_tc.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART / out_png.name)
    return out_png


def make_fig2() -> Path:
    c3 = pd.read_parquet(OUT / "mode_c3_fgk_scored.parquet")
    all_ext = pd.read_parquet(OUT / "all_galah_extreme_disk_heavy.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)
    plt.subplots_adjust(wspace=0.31)

    # --- Panel A: Quiet Disk FGK Dwarfs [Ba/Fe] vs [Y/Fe] + 5 Dwarf Ba Stars ---
    ax = axes[0]
    ok = (c3["flag_ba_fe"] == 0) & (c3["flag_y_fe"] == 0) & np.isfinite(c3["ba_fe"]) & np.isfinite(c3["y_fe"])
    sub = c3[ok]
    hb = ax.hexbin(sub["y_fe"], sub["ba_fe"], gridsize=65, bins="log", cmap="Blues", mincnt=1, extent=(-0.8, 1.5, -0.8, 1.5))
    m5 = c3[c3["n_heavy_z7"] >= 2]
    ax.scatter(m5["y_fe"], m5["ba_fe"], s=75, c="#d73a49", edgecolors="black", lw=0.9, zorder=5, label=f"5 Dwarf Ba (AGB) binaries ($Z \\geq 7$)")
    # Highlight the dRV = -47.2 km/s binary!
    rv_star = m5[m5["sobject_id"] == 141231002501075]
    if len(rv_star):
        ax.annotate("$\\Delta$RV = $-47.2$ km/s\n(unseen WD donor)", (float(rv_star["y_fe"].iloc[0]), float(rv_star["ba_fe"].iloc[0])),
                    xytext=(0.15, 1.18), fontsize=8.0, arrowprops=dict(arrowstyle="->", color="#24292f"),
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fff8c5", ec="#d4a72c"))
    ax.plot([-0.7, 1.4], [-0.7, 1.4], ":", color="#6e7781", lw=1.0)
    ax.set_xlabel("[Y/Fe] (dex, light s-process)", fontsize=10.5)
    ax.set_ylabel("[Ba/Fe] (dex, heavy s-process)", fontsize=10.5)
    ax.set_title(f"A. Quiet Disk FGK Dwarfs (N = {len(sub):,})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)
    ax.set_xlim(-0.75, 1.45)
    ax.set_ylim(-0.75, 1.45)
    ax.grid(alpha=0.25)

    # --- Panel B: Kiel Diagram Forensic Closure of Apparent Eu+Mo / Eu+Ru Outliers ---
    ax = axes[1]
    def clean_hi(col, thr):
        return (all_ext[f"flag_{col}"] == 0) & (all_ext[col] >= thr)
    all_ext["n_r_fiss"] = clean_hi("eu_fe", 0.65).astype(int) + clean_hi("sm_fe", 0.65).astype(int) + clean_hi("ru_fe", 0.65).astype(int) + clean_hi("mo_fe", 0.65).astype(int)
    s_low = (all_ext["ba_fe"].fillna(0) < 0.30) & (all_ext["y_fe"].fillna(0) < 0.30)
    pure_r = all_ext[(all_ext["n_r_fiss"] >= 2) & s_low]

    # Background sample from quiet FGK dwarfs
    bg = c3.sample(min(8000, len(c3)), random_state=1)
    ax.scatter(bg["teff"], bg["logg"], s=2, c="#afb8c1", alpha=0.25, label="Quiet FGK dwarf survey box (5000–6500 K)")

    eu_mo = pure_r[(pure_r["flag_eu_fe"] == 0) & (pure_r["eu_fe"] >= 0.65) & (pure_r["flag_mo_fe"] == 0) & (pure_r["mo_fe"] >= 0.65)]
    k_dw = pure_r[pure_r["logg"] >= 4.0]
    rest = pure_r[(pure_r["logg"] < 4.0) & (~pure_r.index.isin(eu_mo.index))]

    ax.scatter(eu_mo["teff"], eu_mo["logg"], s=36, c="#d73a49", edgecolors="black", lw=0.5, label=f"Eu+Mo giant blend ridge (N={len(eu_mo)}, mean Mo=$+0.44$)")
    ax.scatter(rest["teff"], rest["logg"], s=32, c="#bf8700", marker="^", edgecolors="black", lw=0.5, label=f"Thick-disk/RGB Eu+Sm/Ru (N={len(rest)})")
    ax.scatter(k_dw["teff"], k_dw["logg"], s=42, c="#8250df", marker="s", edgecolors="black", lw=0.5, label=f"Cool K-dwarf Ru/Sm blends (N={len(k_dw)}, $T<4850$ K)")

    # Draw empty solar-type dwarf search box (5000-6500 K, logg>=4.0)
    rect = plt.Rectangle((5000, 4.0), 1500, 0.85, fill=False, edgecolor="#1f6feb", lw=1.6, ls="--")
    ax.add_patch(rect)
    ax.text(5750, 4.18, "0 non-s-process\nmulti-heavy outliers", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1f6feb",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1f6feb", alpha=0.9))

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlim(6650, 3950)
    ax.set_ylim(4.9, 1.5)
    ax.set_xlabel("$T_{\\rm eff}$ (K)", fontsize=10.5)
    ax.set_ylabel("$\\log g$ (dex)", fontsize=10.5)
    ax.set_title("B. Forensic Closure of All-GALAH (917k) Outliers", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel C: Calibrated Minimum Detectable Heavy-Element Dump Mass ---
    ax = axes[2]
    # Standard solar-metallicity main-sequence convective envelope mass M_cz(Teff) (Pinsonneault et al. 2001)
    teff_grid = np.array([4800, 5200, 5500, 5777, 6000, 6200, 6400], dtype=float)
    mcz_msun = np.array([0.080, 0.045, 0.030, 0.020, 0.009, 0.0025, 0.0006], dtype=float)
    msun_kg = 1.9885e30
    mmoon_kg = 7.342e22
    # Solar photospheric mass fractions X_sun (Asplund et al. 2021)
    x_sun = {"Ba": 1.6e-8, "Y": 1.1e-8, "Ce": 4.0e-9, "Nd": 3.4e-9}
    sig_emp = {"Ba": 0.115, "Y": 0.108, "Ce": 0.173, "Nd": 0.188}
    palette = {"Ba": "#1f6feb", "Y": "#2da44e", "Ce": "#bf8700", "Nd": "#8250df"}

    for el in ["Ba", "Y", "Ce", "Nd"]:
        delta_dex = 5.0 * sig_emp[el]
        fac = (10.0**delta_dex) - 1.0
        dm_moon = fac * x_sun[el] * (mcz_msun * msun_kg) / mmoon_kg
        ax.plot(teff_grid, dm_moon, "o-", lw=2.0, ms=5, color=palette[el], label=f"{el} ($5\\sigma = +{delta_dex:.2f}$ dex)")

    ax.set_yscale("log")
    ax.axhline(1.0, color="#6e7781", ls="--", lw=1.0, alpha=0.8)
    ax.text(4850, 1.18, "1 Lunar Mass ($M_{\\rm Moon}$)", fontsize=8.2, color="#57606a")
    ax.axhline(0.0128, color="#6e7781", ls=":", lw=1.0, alpha=0.8)
    ax.text(4850, 0.0155, "1 Ceres Mass ($9.4\\times10^{20}$ kg)", fontsize=8.2, color="#57606a")
    ax.set_xlabel("Host Star $T_{\\rm eff}$ (K)  [Thinning Convective Zone $\\rightarrow$]", fontsize=10.0)
    ax.set_ylabel("5$\\sigma$ Detectable Pure-Element Dump Mass ($M_{\\rm Moon}$)", fontsize=10.0)
    ax.set_title("C. Calibrated Heavy-Element Polluting Mass Limits", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left", frameon=True)
    ax.grid(alpha=0.25, which="both")

    out_png = OUT / "galah_fig2_fgk_forensics_and_limits.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART / out_png.name)
    return out_png


if __name__ == "__main__":
    p1 = make_fig1()
    p2 = make_fig2()
    print(f"Saved {p1} and {p2} (copied to {ART})")
