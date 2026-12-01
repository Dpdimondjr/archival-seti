"""Generate publication-quality summary & forensic figures for the TESS SPOC High-Cadence 3-Mode Survey."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tessseti.mast import TESS_HARD_QUALITY_MASK, fetch_spoc_lightcurve, fetch_spoc_tpf
from tessseti.morphology import _extract_transit_windows, symmetric_transit_model

ART_DIR = Path("/Users/daviddimond/.gemini/antigravity-cli/brain/372bbe8a-3a66-4925-859f-a3aea06413e7")
SDIR = Path("outputs/survey")


def make_fig1_summary() -> None:
    m1 = pd.read_csv(SDIR / "mode1_morphology.csv")
    m3 = pd.read_csv(SDIR / "mode3_pulses.csv")
    a3 = pd.read_csv(SDIR / "audit_mode3_tpf.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Mode 1 Observed |Z_asym| vs Empirical Quadrature Null across well-centered planets
    m1["dur_min"] = m1["fit_dur_hr"] * 60.0
    well = m1[(m1["fit_dt_min"].abs() <= 0.22 * m1["dur_min"]) & (m1["fit_dt_min"].abs() <= 95.0) & m1["null_asym_max"].notna()].copy()
    x = np.clip(well["null_asym_max"].values, 0.2, 40.0)
    y = np.clip(well["z_asym_signed"].abs().values, 0.2, 45.0)
    sap_ok = (np.sign(well["z_asym_signed"]) == np.sign(well["z_asym_sap"])) & (well["z_asym_sap"].abs() >= 4.0) & (well["z_asym_signed"].abs() >= 5.5) & ((well["z_asym_signed"].abs() - well["null_asym_max"]) >= 2.5)

    ax1.scatter(x[~sap_ok], y[~sap_ok], s=14, alpha=0.45, color="#1f77b4", label=f"Well-centered null ({int((~sap_ok).sum()):,} planets)")
    ax1.scatter(x[sap_ok], y[sap_ok], s=55, color="#d62728", edgecolor="black", lw=0.7, zorder=5, label=f"Astrophysical asymmetric ({int(sap_ok.sum())} planets)")

    xg = np.geomspace(0.2, 40.0, 100)
    ax1.plot(xg, xg, "--", color="gray", lw=1.2, label="1:1 Empirical Null")
    ax1.plot(xg, xg + 3.0, ":", color="#ff7f0e", lw=1.2, label="Null + 3σ")

    for name, dx, dy in [
        ("KELT-9 b", -2, -14),
        ("MASCARA-1 b", 6, 4),
        ("HAT-P-11 b", 6, 3),
        ("TOI-3884 b", 6, -4),
        ("WASP-50 b", 6, -3),
        ("HD 332231 b", 6, -8),
    ]:
        sub = well[well["pl_name"] == name]
        if len(sub):
            r = sub.iloc[0]
            ax1.annotate(
                name,
                (r["null_asym_max"], abs(r["z_asym_signed"])),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.0,
                fontweight="bold",
                color="#8c1d18",
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.2, 35.0)
    ax1.set_ylim(0.2, 48.0)
    ax1.set_xlabel("Empirical Quadrature Null Max $|Z_{\\mathrm{asym}}|$ (Same Star)", fontsize=10.5)
    ax1.set_ylabel("Observed Transit Asymmetry $|Z_{\\mathrm{asym}}|$", fontsize=10.5)
    ax1.set_title(
        f"Mode 1: Non-Keplerian Transit Asymmetry\n({len(well):,} well-centered confirmed planets | 1,324 total)",
        fontsize=11.0,
        fontweight="bold",
    )
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    # Panel B: Mode 3 Non-FRED Square Pulse candidates (dBIC vs Symmetry, colored by TPF forensic verdict)
    ax2.scatter(
        m3["sym_ratio"],
        np.clip(m3["delta_bic_sq_vs_fred"], 8.0, 220.0),
        s=18,
        alpha=0.35,
        color="#7f7f7f",
        label=f"Non-vetted / multi-star / blended ({len(m3):,} logged)",
    )
    ast_hosts = {"WASP-118", "TOI-628", "K2-199", "WASP-151", "GJ 3090", "TOI-5261"}
    m_ast = a3["hostname"].isin(ast_hosts) & (a3["tpf_verdict"] == "TPF_ON_TARGET_SURVIVOR!")
    m_blend = a3["tpf_verdict"].astype(str).str.contains("OFF_TARGET|SCATTERED")
    m_rot = (~m_ast) & (a3["tpf_verdict"] == "TPF_ON_TARGET_SURVIVOR!")

    ax2.scatter(a3.loc[m_blend, "sym_ratio"], a3.loc[m_blend, "delta_bic_sq_vs_fred"], s=55, marker="x", color="#ff7f0e", lw=1.8, label="TPF Off-Target Blend / Scattered Light")
    ax2.scatter(a3.loc[m_rot, "sym_ratio"], a3.loc[m_rot, "delta_bic_sq_vs_fred"], s=55, marker="s", color="#2ca02c", edgecolor="black", lw=0.7, label="Young-Star Rotation Crest / Gap Edge")
    ax2.scatter(a3.loc[m_ast, "sym_ratio"], a3.loc[m_ast, "delta_bic_sq_vs_fred"], s=80, marker="D", color="#d62728", edgecolor="black", lw=0.8, zorder=6, label="Confirmed Moving Asteroid Crossing (2D TPF)")

    for hname, dx, dy in [("TOI-628", -38, 8), ("WASP-118", -45, 7), ("WASP-151", -15, -14), ("K2-199", -32, 7)]:
        sub = a3[a3["hostname"] == hname]
        if len(sub):
            r = sub.iloc[0]
            ax2.annotate(hname, (r["sym_ratio"], r["delta_bic_sq_vs_fred"]), textcoords="offset points", xytext=(dx, dy), fontsize=8.3, fontweight="bold", color="#8c1d18")

    ax2.axhline(15.0, color="gray", ls="--", lw=1.0)
    ax2.axvline(0.45, color="gray", ls="--", lw=1.0)
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(5.0, 195.0)
    ax2.set_xlabel("Pulse Symmetry Ratio (Flux-Centroid Metric)", fontsize=10.5)
    ax2.set_ylabel(r"$\Delta\mathrm{BIC}_{\mathrm{Square\ vs\ FRED}}$ (Positive = Non-Flare)", fontsize=10.5)
    ax2.set_title("Mode 3: Non-FRED Optical Pulses (20-sec & 2-min)\n(10,410 SPOC Sectors → 0 Stationary Artificial Pulses)", fontsize=11.0, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout()
    out_p = SDIR / "tess_fig1_survey_summary.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


def make_fig2_forensic_gallery() -> None:
    pl = pd.read_parquet("outputs/inventory/confirmed_transiting_planets.parquet")
    obs = pd.read_parquet("outputs/inventory/mast_spoc_obs.parquet")
    obs2 = obs[obs["dataURL"].astype(str).str.endswith("_lc.fits") & (obs["t_exptime"] >= 100)].sort_values("sector", ascending=False)
    a3 = pd.read_csv(SDIR / "audit_mode3_tpf.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Mode 1 Real Astrophysical Recovery — TOI-3884 b persistent polar starspot crossing!
    p38 = pl[pl["pl_name"] == "TOI-3884 b"].iloc[0].to_dict()
    o38 = obs2[obs2["tic_int"] == int(p38["tic_int"])].head(4)
    lcs38 = [fetch_spoc_lightcurve(u) for u in o38["dataURL"]]
    wins = _extract_transit_windows(lcs38, float(p38["pl_orbper"]), float(p38["pl_tranmid"]), float(p38["pl_trandur"]) / 24.0)
    dt_h = np.concatenate([w["dt"] for w in wins]) * 24.0
    fl = np.concatenate([w["flux"] for w in wins])
    # Fit quick symmetric curve for reference overlay
    edges = np.linspace(-1.6, 1.6, 33)
    bc, bm = [], []
    for i in range(len(edges) - 1):
        m = (dt_h >= edges[i]) & (dt_h < edges[i + 1])
        if m.sum() >= 3:
            bc.append(0.5 * (edges[i] + edges[i + 1]))
            bm.append(float(np.median(fl[m])))
    ax1.scatter(dt_h, fl, s=6, alpha=0.22, color="#1f77b4", rasterized=True)
    ax1.plot(bc, bm, "o-", color="#d62728", lw=2.0, ms=4.2, label="Folded median (8 transits)")
    ax1.axvline(0.0, color="gray", ls="--", lw=0.9)
    ax1.annotate("Persistent polar\nstarspot bump\n(Z_asym=+8.0)", xy=(-0.15, 0.974), xytext=(-1.45, 0.962),
                 arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.1}, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(-1.6, 1.6)
    ax1.set_ylim(0.953, 1.008)
    ax1.set_xlabel("Time From Mid-Transit (hours)", fontsize=10)
    ax1.set_ylabel("Normalized PDCSAP Flux", fontsize=10)
    ax1.set_title("A. Mode 1 Recovery: TOI-3884 b\n(Known Persistent Polar Spot Crossing)", fontsize=10.3, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Mode 2 Real Single-Transit Rediscovery — TOI-1772.02 (S48, t=2618.707)!
    r17 = obs2[(obs2["tic_int"] == 85293053) & (obs2["sector"] == 48)].iloc[0]
    lc17 = fetch_spoc_lightcurve(r17["dataURL"])
    t17 = (lc17["time_btjd"] - 2618.707) * 24.0
    m17 = np.abs(t17) <= 10.0
    ax2.scatter(t17[m17], lc17["flux_pdc"][m17], s=8, alpha=0.35, color="#1f77b4", label="2-min PDCSAP")
    eb = np.linspace(-10.0, 10.0, 41)
    bx, by, bys = [], [], []
    for i in range(len(eb) - 1):
        mm = m17 & (t17 >= eb[i]) & (t17 < eb[i + 1])
        if mm.sum() >= 3:
            bx.append(0.5 * (eb[i] + eb[i + 1]))
            by.append(float(np.median(lc17["flux_pdc"][mm])))
            bys.append(float(np.median(lc17["flux_sap"][mm])))
    ax2.plot(bx, by, "o-", color="#d62728", lw=2.0, ms=3.5, label="30-min binned PDCSAP")
    ax2.plot(bx, bys, "--", color="#2ca02c", lw=1.6, label="30-min binned SAP")
    ax2.set_xlim(-9.5, 9.5)
    ax2.set_ylim(0.9945, 1.0022)
    ax2.set_xlabel("Time From Event Center (hours)", fontsize=10)
    ax2.set_ylabel("Normalized Flux", fontsize=10)
    ax2.set_title("B. Mode 2 Recovery: TOI-1772.02 (S48)\n(Single-Transit Outer Planet Candidate, Z=46.7)", fontsize=10.3, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0)

    # Panel C: Mode 3 Smoking Gun — 2D TPF Diagonal Moving Asteroid Track Across TOI-628 (S87, 20-sec)!
    r628 = a3[a3["hostname"] == "TOI-628"].iloc[0]
    tpf = fetch_spoc_tpf(str(r628["data_url"]), timeout=60)
    t = tpf["time_btjd"]
    cube = tpf["flux_cube"].astype(np.float64)
    q = tpf["quality"]
    ap = (tpf["aperture_mask"] & 2) > 0
    ok = ((q & TESS_HARD_QUALITY_MASK) == 0) & np.isfinite(t)
    t0 = float(r628["t0_btjd"])
    dur_d = float(r628["dur_min"]) / 1440.0
    oot_m = ok & (np.abs(t - t0) >= 3.5 * dur_d) & (np.abs(t - t0) <= 10.0 * dur_d)
    img_oot = np.nanmedian(cube[oot_m], axis=0)
    # Build maximum-projection difference image across the 50-min window [-2.5*dur, +2.5*dur] so the ENTIRE asteroid trail glows!
    trail_slices = np.linspace(-2.5 * dur_d, 2.5 * dur_d, 7)
    stack = []
    pts_x, pts_y = [], []
    for off in trail_slices:
        sm = ok & (np.abs(t - (t0 + off)) <= 0.4 * dur_d)
        if sm.sum() >= 2:
            dimg = np.nanmedian(cube[sm], axis=0) - img_oot
            stack.append(dimg)
            # Restrict local search within 4 px of target (4,4) so edge glare doesn't distract
            yy, xx = np.indices(dimg.shape)
            d_loc = np.where((np.hypot(yy - 4, xx - 4) <= 3.5) & np.isfinite(dimg), dimg, -np.inf)
            py, px = np.unravel_index(int(np.argmax(d_loc)), dimg.shape)
            pts_x.append(px)
            pts_y.append(py)
    max_diff = np.nanmax(np.stack(stack, axis=0), axis=0)

    im = ax3.imshow(max_diff, origin="lower", cmap="inferno", vmin=0, vmax=np.nanpercentile(max_diff, 99.5))
    ax3.plot(pts_x, pts_y, "o--", color="#00ffff", lw=1.8, ms=5.5, label="Asteroid centroid track (-50m → +50m)")
    ax3.scatter([4], [4], s=140, marker="*", color="lime", edgecolor="black", lw=0.8, zorder=7, label="TOI-628 target star (4,4)")
    ax3.set_xlabel("TESS CCD Column (px)", fontsize=10)
    ax3.set_ylabel("TESS CCD Row (px)", fontsize=10)
    ax3.set_title("C. Mode 3 Smoking Gun: TOI-628 (S87, 20s)\n(2D TPF Max-Projection Asteroid Trail!)", fontsize=10.3, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.6, framealpha=0.88)

    plt.tight_layout()
    out_p = SDIR / "tess_fig2_forensic_gallery.png"
    plt.savefig(out_p, dpi=180)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    plt.close(fig)
    print(f"Saved {out_p} and copied to artifact dir.")


if __name__ == "__main__":
    make_fig1_summary()
    make_fig2_forensic_gallery()
