"""Pilot Kp-lambda0 laser tomography run on Proxima Centauri (ESO ESPRESSO)."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lasertomo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lasertomo.ingest import load_cube
from lasertomo.inject import run_injection_recovery
from lasertomo.orbit import unit_orbital_velocity
from lasertomo.residuals import build_residuals
from lasertomo.tomography import empirical_null_max_z, scan_kp_lambda

PROXIMA_RA = 217.392321
PROXIMA_DEC = -62.676075
PROXIMA_DIST_PC = 1.30119
PROXIMA_SYS_RV = -21.36  # km/s (confirmed from ESPRESSO CCF RV)

# Confirmed planets from NASA Exoplanet Archive (Faria et al. 2022 / Anglada-Escude et al. 2016)
PLANETS = [
    {
        "name": "Proxima Cen b",
        "period_d": 11.18465,
        "t_tran": 2457897.9,
        "ecc": 0.0,
        "k_max_kms": 47.23,
        "kp_scan_max": 56.0,
    },
    {
        "name": "Proxima Cen d",
        "period_d": 5.12338,
        "t_tran": None,
        "t_peri": 2460557.55,
        "omega_star_deg": 4.0,
        "ecc": 0.0,
        "k_max_kms": 61.27,
        "kp_scan_max": 68.0,
    },
]


def plot_summary(
    out_dir: Path,
    planet_name: str,
    scan_res,
    null_max: np.ndarray,
    cube,
    u_orb: np.ndarray,
) -> None:
    slug = planet_name.lower().replace(" ", "_")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(scan_res.kp_grid, scan_res.max_z_per_kp, color="#2650c2", lw=1.8, label="Max calibrated Z")
    ax.axhline(np.max(null_max), color="#a8382a", ls="--", lw=1.2, label=f"Empirical null max ({np.max(null_max):.2f}σ)")
    ax.axhline(np.median(null_max), color="#8a5a0c", ls=":", lw=1.2, label=f"Empirical null med ({np.median(null_max):.2f}σ)")
    ax.set_xlabel("Planetary orbital velocity semi-amplitude $K_p$ (km/s)")
    ax.set_ylabel("Max calibrated detection $Z$ across 3772–7900 Å")
    ax.set_title(f"{planet_name} — ESPRESSO $K_p$ Scan")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.hist(null_max, bins=8, color="#9aa3b4", alpha=0.8, edgecolor="black", label="Time-scrambled null trials")
    obs_max = float(np.max(scan_res.max_z_per_kp[scan_res.kp_grid >= 4.0]))
    ax.axvline(obs_max, color="#2650c2", lw=2.0, label=f"Observed max ($K_p \\geq 4$): {obs_max:.2f}σ")
    ax.set_xlabel("Global max $Z$ across scan")
    ax.set_ylabel("Null trials")
    ax.set_title(f"{planet_name} — Empirical Null Distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / f"{slug}_kp_scan.png", dpi=150)
    plt.close(fig)

    # Plot top 4 candidates (stacked profile + phase-sorted 2D residual trail) if any exist
    if len(scan_res.candidates) > 0:
        top_df = scan_res.candidates.head(4)
        fig, axes = plt.subplots(len(top_df), 2, figsize=(11, 3.0 * len(top_df)), squeeze=False)
        for row_idx, (_, row) in enumerate(top_df.iterrows()):
            p0 = int(row["p0"])
            kp = float(row["kp_kms"])
            shifts = (kp * u_orb) / cube.dv_kms
            half = 18
            dp = np.arange(-half, half + 1)
            n_ep = cube.resid.shape[0]
            trail = np.zeros((n_ep, len(dp)), dtype=np.float32)
            prof_n = np.zeros(len(dp), dtype=np.float64)
            prof_d = np.zeros(len(dp), dtype=np.float64)
            for i in range(n_ep):
                c = p0 + float(shifts[i])
                idx = np.round(c).astype(int) + dp
                ok = (idx >= 0) & (idx < cube.resid.shape[1])
                sig = np.sqrt(np.where(cube.inv_var[i, np.clip(idx, 0, cube.resid.shape[1] - 1)] > 0,
                                       1.0 / np.maximum(cube.inv_var[i, np.clip(idx, 0, cube.resid.shape[1] - 1)], 1e-30),
                                       np.inf))
                r_seg = cube.resid[i, np.clip(idx, 0, cube.resid.shape[1] - 1)]
                w_seg = cube.inv_var[i, np.clip(idx, 0, cube.resid.shape[1] - 1)]
                trail[i, ok] = np.where(np.isfinite(sig[ok]), r_seg[ok] / sig[ok], 0.0)
                prof_n[ok] += w_seg[ok] * r_seg[ok]
                prof_d[ok] += w_seg[ok]

            ax0 = axes[row_idx, 0]
            v_kms = dp * cube.dv_kms
            prof = np.where(prof_d > 0, prof_n / np.maximum(prof_d, 1e-30), 0.0)
            ax0.step(v_kms, prof * 1e15, where="mid", color="#2650c2", lw=1.2)
            ax0.axvline(0.0, color="#a8382a", ls="--", lw=0.9)
            ax0.set_title(
                f"λ={row['wave_bary_A']:.3f} Å | Kp={kp:.1f} km/s | Z={row['z_cal']:.2f} "
                f"| LOO1={row['z_loo1']:.2f} | pass={row['vet_pass']}",
                fontsize=9,
            )
            ax0.set_xlabel("Velocity offset (km/s)")
            ax0.set_ylabel("Residual ($10^{-15}$ cgs)")
            ax0.grid(alpha=0.25)

            ax1 = axes[row_idx, 1]
            order = np.argsort(u_orb)
            im = ax1.imshow(
                trail[order],
                aspect="auto",
                origin="lower",
                extent=[v_kms[0], v_kms[-1], 0, n_ep],
                vmin=-3.0,
                vmax=3.0,
                cmap="coolwarm",
            )
            ax1.axvline(0.0, color="black", ls="--", lw=0.8)
            ax1.set_title("Epoch Z-score trail (aligned in planet frame)", fontsize=9)
            ax1.set_xlabel("Velocity offset (km/s)")
            ax1.set_ylabel("Epoch (sorted by $u_{\\rm orb}$)")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.savefig(out_dir / f"{slug}_top_candidates.png", dpi=150)
        plt.close(fig)


def plot_injection(out_dir: Path, inj_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for w0, grp in inj_df.groupby("wave_A"):
        ax.plot(grp["tx10m_inj_w"], grp["peak_z_cal"], marker="o", lw=1.5, label=f"{w0:.0f} Å")
    ax.axhline(6.0, color="#a8382a", ls="--", lw=1.2, label="6σ detection threshold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Injected continuous laser power (Watts, 10 m transmitter at 1.30 pc)")
    ax.set_ylabel("Recovered calibrated $Z$-score")
    ax.set_title("Proxima Cen b — End-to-End ESPRESSO Laser Injection-Recovery")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "proxima_b_injection_recovery.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    cache_dir = Path("outputs/cache")
    out_dir = Path("outputs/proxima_cen")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pre-ingested public ESPRESSO spectra cube for Proxima Cen
    data, meta = load_cube(cache_dir, "Proxima Cen")
    wave = data["wave"]
    flux = data["flux"]
    err = data["err"]
    good = data["good"]
    dv_kms = float(data["dv_kms"])
    bjd = meta["bjd"].to_numpy(dtype=np.float64)
    berv = meta["berv_kms"].to_numpy(dtype=np.float64)
    raw_catg = meta["raw_catg"].to_numpy()
    sys_rv = float(np.nanmedian(meta["ccf_rv_kms"]))

    print(f"\nLoaded Proxima Cen cube: {flux.shape}, baseline={bjd.max()-bjd.min():.1f} d, "
          f"BERV=[{berv.min():.1f}, {berv.max():.1f}] km/s, median CCF RV={sys_rv:.3f} km/s")

    # 2. Build cleaned two-frame differential residuals + LSF matched-filter cube
    t0 = time.time()
    cube = build_residuals(
        wave=wave,
        flux=flux,
        err=err,
        good=good,
        bjd=bjd,
        berv_kms=berv,
        dv_kms=dv_kms,
        spec_res=140000.0,
    )
    print(f"Built two-frame residual + matched-filter cube in {time.time() - t0:.1f}s "
          f"(sigma_LSF={cube.sigma_lsf_px:.3f} px)")

    # 3. Scan Proxima Cen b and Proxima Cen d
    for pl in PLANETS:
        print(f"\n=== Scanning {pl['name']} (P={pl['period_d']} d, K_max={pl['k_max_kms']:.2f} km/s) ===")
        u_orb = unit_orbital_velocity(
            bjd,
            period_d=pl["period_d"],
            t_tran=pl.get("t_tran"),
            t_peri=pl.get("t_peri"),
            ecc=pl["ecc"],
            omega_star_deg=pl.get("omega_star_deg", 90.0),
        )
        kp_grid = np.arange(0.0, pl["kp_scan_max"] + 0.1, 1.0)
        t1 = time.time()
        res = scan_kp_lambda(
            cube=cube,
            u_orb=u_orb,
            kp_grid=kp_grid,
            dist_pc=PROXIMA_DIST_PC,
            sys_rv_kms=sys_rv,
            z_thresh=5.5,
            kp_min_orbit=4.0,
            raw_catg=raw_catg,
        )
        print(f"  Scan completed in {time.time() - t1:.1f}s | median empirical MAD={np.median(res.emp_mad_per_kp):.3f}")
        print(f"  Max Z (Kp >= 4 km/s): {np.max(res.max_z_per_kp[kp_grid >= 4.0]):.2f}σ "
              f"| Max Z (Kp = 0): {res.max_z_per_kp[0]:.2f}σ")
        print(f"  Candidates >= 5.5σ: {len(res.candidates)} | Vetted survivors: "
              f"{int(res.candidates['vet_pass'].sum()) if len(res.candidates) else 0}")

        slug = pl["name"].lower().replace(" ", "_")
        res.candidates.to_csv(out_dir / f"{slug}_candidates.csv", index=False)
        if len(res.candidates) > 0:
            cols = [
                "wave_bary_A", "kp_kms", "z_cal", "z_loo1", "z_kp0", "z_neg_kp",
                "max_ep_frac", "frac_pos_ep", "fit_fwhm_kms", "tx10m_w", "vet_pass"
            ]
            print(res.candidates[cols].head(10).to_string(index=False))

        # Empirical null calibration via scrambled epoch timestamps
        t2 = time.time()
        null_max = empirical_null_max_z(cube, u_orb, kp_grid, kp_min_orbit=4.0, n_trials=8, seed=42)
        print(f"  Empirical null max-Z (8 trials, {time.time() - t2:.1f}s): "
              f"median={np.median(null_max):.2f}σ, max={np.max(null_max):.2f}σ, all={np.round(null_max, 2)}")
        plot_summary(out_dir, pl["name"], res, null_max, cube, u_orb)

    # 4. End-to-end physical injection-recovery on Proxima Cen b
    print("\n=== Running end-to-end raw-flux injection-recovery on Proxima Cen b ===")
    t3 = time.time()
    u_b = unit_orbital_velocity(bjd, period_d=PLANETS[0]["period_d"], t_tran=PLANETS[0]["t_tran"], ecc=0.0)
    kp_grid_b = np.arange(0.0, PLANETS[0]["kp_scan_max"] + 0.1, 1.0)
    inj_df = run_injection_recovery(
        wave=wave,
        flux=flux,
        err=err,
        good=good,
        bjd=bjd,
        berv_kms=berv,
        u_orb=u_b,
        kp_grid=kp_grid_b,
        dist_pc=PROXIMA_DIST_PC,
        sys_rv_kms=sys_rv,
        dv_kms=dv_kms,
        spec_res=140000.0,
        eirp_grid_w=[3e14, 1e15, 3e15, 1e16, 3e16, 1e17],
        wave_bands_A=[4550.0, 5150.0, 5650.0, 6150.0, 6650.0, 7150.0, 7550.0],
        kp_inject_kms=30.0,
        z_detect=6.0,
        raw_catg=raw_catg,
    )
    inj_df.to_csv(out_dir / "proxima_b_injection_recovery.csv", index=False)
    print(f"Injection-recovery finished in {time.time() - t3:.1f}s:")
    piv = inj_df.pivot(index="wave_A", columns="eirp_inj_w", values="peak_z_cal")
    print("\nRecovered calibrated Z-score (rows=wavelength A, cols=EIRP Watts):")
    print(piv.round(1).to_string())
    piv_pass = inj_df.pivot(index="wave_A", columns="eirp_inj_w", values="vet_passed")
    print("\nVetting passed (True/False):")
    print(piv_pass.to_string())
    plot_injection(out_dir, inj_df)

    print(f"\nAll done in {time.time() - t_start:.1f}s! Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
