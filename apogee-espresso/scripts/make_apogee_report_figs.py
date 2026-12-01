"""Generate publication-quality summary figures for the APOGEE DR17 Near-IR (1.51-1.70 um) Laser SETI survey."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ART_DIR = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")
OUT_DIR = Path("outputs/apogee")


def make_fig1_sample_and_limits() -> None:
    t = pd.read_parquet(OUT_DIR / "targets.parquet").drop_duplicates("apogee_id")
    t["apogee_id"] = t["apogee_id"].astype(str).str.strip()
    done = set(x.strip() for x in (OUT_DIR / "done_ids.txt").read_text().splitlines() if x.strip())
    td = t[t["apogee_id"].isin(done)].copy()
    inj = pd.read_csv(OUT_DIR / "apogee_injection_calibration.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: 13,624 nearby stars — Distance vs RV_Teff colored by log10(SNR)
    ok = td["rv_teff"].notna() & (td["rv_teff"] > 2500) & (td["rv_teff"] < 12000) & (td["snr"] > 0)
    sub = td[ok]
    sc = ax1.scatter(
        sub["dist_pc"],
        sub["rv_teff"],
        c=np.log10(np.clip(sub["snr"], 50, 2000)),
        s=3.5,
        alpha=0.55,
        cmap="viridis",
        rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label(r"$\log_{10}(\mathrm{Combined\ SNR})$", fontsize=10)
    ax1.set_xlabel("Gaia eDR3 Distance (pc)", fontsize=11)
    ax1.set_ylabel(r"APOGEE $T_{\mathrm{eff}}$ (K)", fontsize=11)
    ax1.set_title(
        f"APOGEE DR17 Nearby Multi-Visit Sample\n({len(td):,} stars | {int(td['nvisits'].sum()):,} visits | 1.51–1.70 µm)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xlim(0, 155)
    ax1.set_ylim(2800, 10500)
    ax1.grid(alpha=0.25)

    # Panel B: Raw-flux Injection-Recovery 10-sigma Sensitivity Limits at 1550-1620 nm
    # Compute 10-sigma extrapolated tx10m_w from recovered injections per (apogee_id, wave_A)
    rec_d = inj[inj["diff_recovered"] == True].copy()
    rec_d["tx10m_10sig_w"] = rec_d["tx10m_inj_w"] * (10.0 / rec_d["diff_z"])
    star_lim_d = rec_d.groupby(["apogee_id", "dist_pc", "wave_A"])["tx10m_10sig_w"].median().reset_index()

    rec_s = inj[inj["static_recovered"] == True].copy()
    rec_s["tx10m_10sig_w"] = rec_s["tx10m_inj_w"] * (10.0 / rec_s["static_z"])
    star_lim_s = rec_s.groupby(["apogee_id", "dist_pc", "wave_A"])["tx10m_10sig_w"].median().reset_index()

    # Plot d^2 scaling band from the empirical 6-11 pc injection anchors
    d_grid = np.geomspace(5.0, 160.0, 200)
    # Normalize each anchor to 10 pc
    norm_d = star_lim_d["tx10m_10sig_w"] / ((star_lim_d["dist_pc"] / 10.0) ** 2)
    p20, p50, p80 = np.percentile(norm_d, [15, 50, 85])
    ax2.fill_between(
        d_grid,
        (p20 * (d_grid / 10.0) ** 2) / 1e3,
        (p80 * (d_grid / 10.0) ** 2) / 1e3,
        color="#1f77b4",
        alpha=0.18,
        label="Mode 2 (differential) 10σ scaling band (M–G dwarfs)",
    )
    ax2.plot(
        d_grid,
        (p50 * (d_grid / 10.0) ** 2) / 1e3,
        color="#1f77b4",
        lw=2.0,
        label=f"Mode 2 median scaling (~{p50/1e3:.1f} kW at 10 pc)",
    )

    norm_s = star_lim_s["tx10m_10sig_w"] / ((star_lim_s["dist_pc"] / 10.0) ** 2)
    s50 = float(np.median(norm_s))
    ax2.plot(
        d_grid,
        (s50 * (d_grid / 10.0) ** 2) / 1e3,
        color="#d62728",
        lw=1.8,
        ls="--",
        label=f"Mode 1 (persistent) median (~{s50/1e3:.0f} kW at 10 pc)",
    )

    ax2.scatter(
        star_lim_d["dist_pc"],
        star_lim_d["tx10m_10sig_w"] / 1e3,
        s=55,
        color="#1f77b4",
        edgecolor="black",
        lw=0.7,
        zorder=5,
        label="Raw-flux injection anchors (Mode 2)",
    )
    ax2.scatter(
        star_lim_s["dist_pc"],
        star_lim_s["tx10m_10sig_w"] / 1e3,
        s=55,
        marker="s",
        color="#d62728",
        edgecolor="black",
        lw=0.7,
        zorder=5,
        label="Raw-flux injection anchors (Mode 1)",
    )

    # Human laser benchmarks
    ax2.axhline(100.0, color="#2ca02c", ls=":", lw=1.4)
    ax2.text(5.8, 125.0, "100 kW industrial fiber laser", color="#2ca02c", fontsize=8.5, ha="left", fontweight="bold")
    ax2.axhline(1000.0, color="#ff7f0e", ls=":", lw=1.4)
    ax2.text(5.8, 1250.0, "1 MW directed-energy laser", color="#ff7f0e", fontsize=8.5, ha="left", fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(5.2, 160.0)
    ax2.set_ylim(0.8, 3e5)
    ax2.set_xlabel("Distance (pc)", fontsize=11)
    ax2.set_ylabel("10σ Min. Transmitter Power (kW, 10 m Aperture)", fontsize=11)
    ax2.set_title("Calibrated 1550 nm Near-IR Laser Sensitivity\n(Raw-Flux Injection-Recovery Anchors)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    out_p = OUT_DIR / "apogee_fig1_sensitivity_and_sample.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


def make_fig2_forensic_artifacts() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Mode 1 #7 (2M12462880+2620402) apStar smooth Gaussian vs apVisit 4-px flat-top boxcar + control stars on fiber 28!
    ax = axes[0]
    px = np.arange(-4, 5)
    apstar_norm = np.array([5766.1, 5606.7, 5843.7, 6777.6, 7367.6, 6942.3, 5947.2, 5588.4, 5760.3]) / 5749.7
    apvis_targ = np.array([5788.08, 5745.53, 5755.17, 7107.30, 7315.78, 7253.67, 7212.69, 5727.13, 5769.46]) / 5731.15
    ctrl_1 = np.array([1.023, 1.003, 1.275, 1.234, 1.222, 1.214, 0.988, 0.978, 0.979])
    ctrl_2 = np.array([1.005, 1.012, 1.233, 1.217, 1.218, 1.196, 1.001, 1.009, 1.002])

    ax.plot(px, apstar_norm, "o-", color="#1f77b4", lw=2.2, label="2M12462880 apStar (47.5σ smooth)")
    ax.step(px - 0.5, apvis_targ, where="mid", color="#d62728", lw=2.2, label="2M12462880 apVisit (flat-top)")
    ax.step(px + 0.5, ctrl_1, where="mid", color="#2ca02c", lw=1.6, ls="--", label="Control: 2M10011007 (f028)")
    ax.step(px + 0.5, ctrl_2, where="mid", color="#9467bd", lw=1.6, ls=":", label="Control: 2M04420584 (f028)")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_title("A. Localized 2-Col apFlat Gain Defect\n(apo25m f028, chip c, col 605–606, mask=0)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Relative Pixel Offset", fontsize=10)
    ax.set_ylabel("Normalized Flux (F / Continuum)", fontsize=10)
    ax.set_ylim(0.92, 1.46)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: Mode 2 #1 (2M14271910+5802422) alternating dither sawtooth in apVisit vs smooth apStar
    ax = axes[1]
    apstar_m2 = np.array([55.0, 67.3, 80.9, 71.6, 56.8, 49.2, 43.5]) / 48.6
    apvis_m2 = np.array([51.72, 50.42, 77.62, 50.59, 113.57, 43.51, 76.68, 50.75, 48.14]) / 48.14
    ax.plot(np.arange(-3, 4), apstar_m2, "o-", color="#1f77b4", lw=2.2, label="apStar resampled (19.1σ smooth)")
    ax.plot(np.arange(-4, 5), apvis_m2, "s--", color="#d62728", lw=1.8, label="Native apVisit (dither A/B sawtooth)")
    # Highlight odd (dither A) vs even (dither B)
    ax.scatter([-3, -1, 1, 3], apvis_m2[[1, 3, 5, 7]], s=65, color="#2ca02c", zorder=6, label="Dither A pixels (flat continuum!)")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_title("B. Single-Dither Cosmic Ray Sawtooth\n(2M14271910, 7807-57828-f196, mask=0)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Relative Pixel Offset", fontsize=10)
    ax.set_ylabel("Normalized Flux (F / Continuum)", fontsize=10)
    ax.set_ylim(0.8, 2.95)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel C: Mode 2 #18 (2M08133481+2811375) 1-of-6 single-exposure CR in ap1D
    ax = axes[2]
    px7 = np.arange(-3, 4)
    f_hit = np.array([3475.1, 4484.8, 5662.4, 6933.5, 4994.0, 3168.7, 3007.3]) / 3168.7
    f_prev = np.array([3387.9, 3568.1, 3727.7, 3638.4, 3307.8, 3345.3, 3234.7]) / 3345.3
    f_next = np.array([3226.7, 3428.9, 3394.7, 3245.0, 2969.2, 2908.4, 2956.4]) / 3245.0
    f_later = np.array([4162.9, 4276.5, 4206.1, 4014.7, 3879.9, 3807.8, 3688.1]) / 3900.0
    ax.plot(px7, f_hit, "o-", color="#d62728", lw=2.3, label="Frame 19190021 (dith=13.5, +119%)")
    ax.plot(px7, f_next, "s-", color="#1f77b4", lw=1.8, label="Frame 19190022 (SAME dith=13.5!)")
    ax.plot(px7, f_prev, "^--", color="#2ca02c", lw=1.4, alpha=0.85, label="Frame 19190020 (dith=13.0)")
    ax.plot(px7, f_later, "v:", color="#7f7f7f", lw=1.4, alpha=0.85, label="Frame 19190025 (dith=13.5)")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_title("C. Single-Exposure (1/6) ap1D Cosmic Ray\n(2M08133481, 8942-57481-f230, 16799.35 Å)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Detector Column Offset (ap1D)", fontsize=10)
    ax.set_ylabel("Normalized Flux (F / Continuum)", fontsize=10)
    ax.set_ylim(0.85, 2.75)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6)

    plt.tight_layout()
    out_p = OUT_DIR / "apogee_fig2_forensic_artifacts.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


if __name__ == "__main__":
    make_fig1_sample_and_limits()
    make_fig2_forensic_artifacts()
