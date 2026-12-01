"""Generate publishable summary figures and calibrated upper-limit tables for the ESPRESSO+HARPS survey."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lasertomo")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lasertomo.tomography import eirp_to_tx_power_w


def main() -> None:
    sdir = Path("outputs/survey")
    fig_dir = sdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ps = pd.read_csv(sdir / "planet_summary.csv")
    oc = pd.read_csv(sdir / "orbit_candidates.csv")
    inj = pd.read_csv(sdir / "injection_limits.csv") if (sdir / "injection_limits.csv").exists() else pd.DataFrame()
    planets = pd.read_parquet(sdir / "exoplanets_100pc.parquet")

    # Deduplicate planet_summary in case a host was re-run
    ps = ps.drop_duplicates(subset=["collection", "hostname", "planet"], keep="last").reset_index(drop=True)

    # Merge V-band magnitude and Teff for continuum-flux scaling of non-injected ESPRESSO hosts
    host_meta = (
        planets.groupby("hostname", as_index=False)
        .agg(sy_vmag=("sy_vmag", "first"), st_teff=("st_teff", "first"), st_rad=("st_rad", "first"))
    )
    ps = ps.merge(host_meta, on="hostname", how="left")

    # --- 1. Calibrate ESPRESSO empirical 5550 A 10-sigma EIRP limit from injection-recovery ---
    # For each injected host, interpolate the exact EIRP where peak_z_cal crosses Z = 8.0 (conservative ~100% vet pass)
    # Only keep hosts that actually ran Mode A (excludes eps Ind A's 45-yr skipped orbit from pre-fix run)
    esp_valid_hosts = set(ps.loc[ps["collection"] == "ESPRESSO", "hostname"].unique())
    inj_floors = []
    if len(inj) > 0:
        for (host, pl), grp in inj[inj["hostname"].isin(esp_valid_hosts)].groupby(["hostname", "planet"]):
            g55 = grp[np.isclose(grp["wave_A"], 5550.0)].sort_values("eirp_inj_w")
            if len(g55) == 0:
                g55 = grp.sort_values("eirp_inj_w")
            # Log-linear interpolation of EIRP at Z = 8.0
            zs = g55["peak_z_cal"].to_numpy(dtype=float)
            es = g55["eirp_inj_w"].to_numpy(dtype=float)
            pos = (zs > 0) & (es > 0)
            if pos.sum() >= 2:
                log_e = np.log10(es[pos])
                log_z = np.log10(zs[pos])
                # Fit linear slope (expected ~1.0 in non-saturated regime) using points below Z=100
                lin = zs[pos] < 100.0
                if lin.sum() >= 2:
                    slope, intercept = np.polyfit(log_e[lin], log_z[lin], 1)
                    eirp_8 = 10.0 ** ((np.log10(8.0) - intercept) / max(slope, 0.4))
                else:
                    eirp_8 = float(es[pos][0] * (8.0 / zs[pos][0]))
            else:
                eirp_8 = float(g55["eirp_inj_w"].min())
            dist_pc = float(g55["dist_pc"].iloc[0])
            n_ep = int(g55["n_epochs"].iloc[0])
            vmag = float(host_meta.loc[host_meta["hostname"] == host, "sy_vmag"].iloc[0])
            tx10 = float(eirp_to_tx_power_w(eirp_8, 5550.0, dish_m=10.0))
            inj_floors.append(
                {
                    "hostname": host,
                    "planet": pl,
                    "dist_pc": dist_pc,
                    "n_epochs": n_ep,
                    "sy_vmag": vmag,
                    "eirp_8sig_w": eirp_8,
                    "tx10m_8sig_w": tx10,
                }
            )
    inj_cal_df = pd.DataFrame(inj_floors).sort_values("dist_pc")

    # Fit photon-noise scaling law across calibrated ESPRESSO hosts:
    # F_line_min ~ sqrt(F_star / N_ep) => EIRP_min ~ d^2 * 10^(-0.2 * V) / sqrt(N_ep)
    esp_ps = ps[ps["collection"] == "ESPRESSO"].copy()
    if len(inj_cal_df) >= 3:
        proxy_cal = (inj_cal_df["dist_pc"] ** 2) * (10.0 ** (-0.2 * inj_cal_df["sy_vmag"])) / np.sqrt(inj_cal_df["n_epochs"])
        k_scale = float(np.median(inj_cal_df["eirp_8sig_w"] / proxy_cal))
        proxy_all = (esp_ps["dist_pc"] ** 2) * (10.0 ** (-0.2 * esp_ps["sy_vmag"].fillna(11.0))) / np.sqrt(esp_ps["n_epochs"])
        esp_ps["est_eirp_8sig_w"] = k_scale * proxy_all
        esp_ps["est_tx10m_8sig_w"] = eirp_to_tx_power_w(esp_ps["est_eirp_8sig_w"].to_numpy(), 5550.0, dish_m=10.0)
        # Override with exact measured injection floor where available
        exact_map = dict(zip(inj_cal_df["hostname"], inj_cal_df["eirp_8sig_w"]))
        esp_ps["is_directly_injected"] = esp_ps["hostname"].isin(exact_map)
        for h, val in exact_map.items():
            m = esp_ps["hostname"] == h
            esp_ps.loc[m, "est_eirp_8sig_w"] = val
            esp_ps.loc[m, "est_tx10m_8sig_w"] = float(eirp_to_tx_power_w(val, 5550.0, dish_m=10.0))

    # --- Figure 1: Sensitivity Limits vs Distance (ESPRESSO Survey) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    if len(esp_ps) > 0 and "est_tx10m_8sig_w" in esp_ps.columns:
        host_esp = esp_ps.groupby("hostname", as_index=False).first()
        non_inj = host_esp[~host_esp["is_directly_injected"]]
        dir_inj = host_esp[host_esp["is_directly_injected"]]

        sc1 = ax.scatter(
            non_inj["dist_pc"],
            non_inj["est_tx10m_8sig_w"],
            c=non_inj["n_epochs"],
            cmap="viridis",
            s=36,
            alpha=0.8,
            edgecolors="none",
            label="ESPRESSO survey hosts (calibrated scaling)",
        )
        ax.scatter(
            dir_inj["dist_pc"],
            dir_inj["est_tx10m_8sig_w"],
            c="#d62728",
            marker="*",
            s=190,
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
            label="Direct raw-flux injection-recovery",
        )
        for _, r in dir_inj.iterrows():
            ax.annotate(
                r["hostname"],
                (r["dist_pc"], r["est_tx10m_8sig_w"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="semibold",
            )
        cb = fig.colorbar(sc1, ax=ax, pad=0.02)
        cb.set_label("ESPRESSO epochs stacked ($N_{\\rm ep}$)")

        for p_w, lbl in [(1.0, "1 W (pointer @ 10 m)"), (100.0, "100 W (lab laser @ 10 m)"), (1e4, "10 kW (industrial @ 10 m)"), (1e6, "1 MW (Starshot-class @ 10 m)")]:
            ax.axhline(p_w, color="#586172", ls=":", lw=0.9, alpha=0.7)
            ax.text(92.0, p_w * 1.18, lbl, fontsize=7.5, ha="right", color="#586172")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0, 115.0)
        ax.set_xlabel("Host star distance (pc)")
        ax.set_ylabel("8σ Continuous Laser Power Limit — 10 m Transmitter (Watts)")
        ax.set_title(
            f"ESO ESPRESSO Planetary-Orbit Laser Tomography — {len(host_esp)} Exoplanet Hosts ({len(esp_ps)} Planets)"
        )
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, which="both", alpha=0.22)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_espresso_sensitivity_limits.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: Observed Max-Z vs Empirical Time-Scrambled Null Max-Z ---
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for coll, color, marker in [("ESPRESSO", "#2650c2", "o"), ("HARPS", "#d97706", "s")]:
        sub = ps[ps["collection"] == coll]
        ax.scatter(
            sub["null_max_z"],
            sub["obs_max_z"],
            c=color,
            marker=marker,
            s=32,
            alpha=0.72,
            label=f"{coll} ({len(sub)} planet-runs)",
        )
    lim_max = max(24.0, float(max(ps["null_max_z"].max(), ps["obs_max_z"].max())) + 1.5)
    ax.plot([4.5, lim_max], [4.5, lim_max], color="black", ls="--", lw=1.1, label="Exact empirical null ($y = x$)")
    ax.plot([4.5, lim_max], [6.5, lim_max + 2.0], color="#a8382a", ls=":", lw=1.0, label="Null + 2σ")

    # Annotate key astrophysical/instrumental outliers we diagnosed
    outliers = ps[ps["z_excess_above_null"] >= 1.8].sort_values("z_excess_above_null", ascending=False).head(8)
    notes = {
        "55 Cnc f": "55 Cnc f (La Silla H₂O)",
        "55 Cnc b": "55 Cnc b (La Silla H₂O)",
        "TOI-700 d": "TOI-700 d (O₂ edge)",
        "HD 108236 b": "HD 108236 b (O₂ edge)",
        "LTT 1445 A b": "LTT 1445 A b (Na I D2)",
        "GJ 887 b": "GJ 887 b (chromospheric)",
        "HD 40307 b": "HD 40307 b (5d BERV)",
        "HD 40307 c": "HD 40307 c (5d BERV)",
        "HD 260655 c": "HD 260655 c (H₂O)",
    }
    for _, r in outliers.iterrows():
        lbl = notes.get(r["planet"], r["planet"])
        ax.annotate(lbl, (r["null_max_z"], r["obs_max_z"]), xytext=(5, 3), textcoords="offset points", fontsize=7.5)

    ax.set_xlim(4.5, lim_max)
    ax.set_ylim(4.5, lim_max)
    ax.set_xlabel("Empirical Time-Scrambled Null Max $Z$ (5 trials)")
    ax.set_ylabel("Observed Planetary-Orbit Max $Z$ ($K_p \\geq 4$ km/s)")
    ax.set_title(f"Planetary-Orbit Tomography: Observed vs Empirical Null ({len(ps)} Planet-Runs)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_observed_vs_empirical_null.png", dpi=160)
    plt.close(fig)

    # --- Figure 3: Wavelength-Resolved Injection-Recovery Curves ---
    if len(inj) > 0:
        hosts_inj = sorted(inj["hostname"].unique(), key=lambda h: float(inj.loc[inj["hostname"] == h, "dist_pc"].iloc[0]))
        n_h = len(hosts_inj)
        ncols = min(4, n_h)
        nrows = int(np.ceil(n_h / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows), squeeze=False)
        for i, h in enumerate(hosts_inj):
            ax = axes[i // ncols, i % ncols]
            sub = inj[inj["hostname"] == h]
            dist = float(sub["dist_pc"].iloc[0])
            nep = int(sub["n_epochs"].iloc[0])
            for w0, grp in sub.groupby("wave_A"):
                g = grp.sort_values("tx10m_inj_w")
                ax.plot(g["tx10m_inj_w"], g["peak_z_cal"], marker="o", lw=1.3, ms=4, label=f"{w0:.0f} Å")
            ax.axhline(6.0, color="#a8382a", ls="--", lw=0.9)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{h} ({dist:.2f} pc, N={nep})", fontsize=9)
            ax.set_xlabel("10 m Laser Power (W)", fontsize=8)
            ax.set_ylabel("Recovered $Z$", fontsize=8)
            ax.grid(True, which="both", alpha=0.22)
            if i == 0:
                ax.legend(fontsize=7)
        for j in range(n_h, nrows * ncols):
            axes[j // ncols, j % ncols].axis("off")
        fig.suptitle("End-to-End Raw-Flux ESPRESSO Laser Injection-Recovery Calibration", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_injection_recovery_grid.png", dpi=150)
        plt.close(fig)

    # Save clean publishable summary CSV + JSON stats
    esp_ps.sort_values(["dist_pc", "hostname", "period_d"]).to_csv(sdir / "espresso_calibrated_limits.csv", index=False)
    inj_cal_df.to_csv(sdir / "espresso_direct_injection_floors.csv", index=False)

    stats = {
        "total_planet_runs": int(len(ps)),
        "unique_hosts": int(ps["hostname"].nunique()),
        "espresso_planet_runs": int((ps["collection"] == "ESPRESSO").sum()),
        "espresso_hosts": int(ps.loc[ps["collection"] == "ESPRESSO", "hostname"].nunique()),
        "harps_planet_runs": int((ps["collection"] == "HARPS").sum()),
        "harps_hosts": int(ps.loc[ps["collection"] == "HARPS", "hostname"].nunique()),
        "total_spectra_processed": int(ps.drop_duplicates(["collection", "hostname"])["n_epochs"].sum()),
        "median_espresso_tx10m_8sig_w": float(esp_ps["est_tx10m_8sig_w"].median()) if "est_tx10m_8sig_w" in esp_ps else None,
        "min_espresso_tx10m_8sig_w": float(esp_ps["est_tx10m_8sig_w"].min()) if "est_tx10m_8sig_w" in esp_ps else None,
    }
    (sdir / "survey_summary_stats.json").write_text(json.dumps(stats, indent=2))
    print("Generated survey figures & calibrated limits:", json.dumps(stats, indent=2))
    if len(inj_cal_df):
        print("\nDirect ESPRESSO 8-sigma injection-recovery floors (5550 A, 10 m transmitter):")
        print(inj_cal_df[["hostname", "planet", "dist_pc", "n_epochs", "eirp_8sig_w", "tx10m_8sig_w"]].to_string(index=False))


if __name__ == "__main__":
    main()
