"""Live real-data astrophysical validation of tessseti on 3 real TESS SPOC benchmark hosts:
  1. BD+05 4868 Ab : MIT/Hon et al. 2025 disintegrating comet-tailed rocky planet (MUST trigger Mode 1 asymmetry & depth-var!)
  2. WASP-121 b    : Textbook clean symmetric hot Jupiter (MUST stay clean null + recover injected Arnold tail & cloaking bump!)
  3. AU Mic        : Hyper-active flaring young M-dwarf in 20-sec cadence (MUST reject real FRED flares, recover injected square pulse!)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.anomalies import search_aperiodic_dippers, search_non_fred_pulses
from tessseti.inject import (
    inject_arnold_asymmetric_transit,
    inject_boyajian_dip,
    inject_cloaking_pulse_in_transit,
    inject_square_pulse,
)
from tessseti.mast import fetch_spoc_lightcurve
from tessseti.morphology import analyze_transit_morphology


def main() -> None:
    inv = Path("outputs/inventory")
    pl = pd.read_parquet(inv / "confirmed_transiting_planets.parquet")
    obs = pd.read_parquet(inv / "mast_spoc_obs.parquet")
    obs_2m = obs[obs["dataURL"].astype(str).str.endswith("_lc.fits") & (obs["t_exptime"] >= 100) & (obs["t_exptime"] <= 140)]
    obs_20s = obs[obs["dataURL"].astype(str).str.endswith("_fast-lc.fits") & (obs["t_exptime"] >= 15) & (obs["t_exptime"] <= 25)]

    # 1. BD+05 4868 Ab — REAL disintegrating planet with cometary egress tail!
    print("=== 1. REAL ASTROPHYSICAL CONTROL: BD+05 4868 Ab (DISINTEGRATING COMET-TAILED EXOPLANET) ===", flush=True)
    bd_rows = pl[pl["hostname"].astype(str).str.contains("BD\\+05 4868", case=False, na=False)]
    if len(bd_rows):
        p_bd = bd_rows.iloc[0].to_dict()
        o_bd = obs_2m[obs_2m["tic_int"] == int(p_bd["tic_int"])].head(4)
        lcs_bd = [fetch_spoc_lightcurve(u) for u in o_bd["dataURL"]]
        res_bd = analyze_transit_morphology(lcs_bd, p_bd)
        print(f"  Planet: {p_bd['pl_name']} (TIC {p_bd['tic_int']}, P={p_bd['pl_orbper']:.4f} d, {len(lcs_bd)} sectors)")
        if res_bd:
            print(
                f"  -> n_tr={res_bd['n_transits']} SNR={res_bd['transit_snr']:.1f} depth={res_bd['fit_depth_ppm']:.0f}ppm | "
                f"Z_asym={res_bd['z_asym_signed']:+.2f} (SAP={res_bd['z_asym_sap']:+.2f}, null_max={res_bd['null_asym_max']:.2f}, Z_rms={res_bd['z_asym_rms']:.2f}) | "
                f"rchi2_depth={res_bd['rchi2_depth']:.2f} max_ep_Z={res_bd['max_ep_z']:.2f} | Z_cent={res_bd['z_cent']:.2f} Z_bkg={res_bd['z_bkg']:.2f}",
                flush=True,
            )
        else:
            print("  -> No Mode 1 result returned!", flush=True)

    # 2. WASP-121 b — Clean symmetric hot Jupiter + raw-flux injection-recovery
    print("\n=== 2. SYMMETRIC CONTROL + RAW-FLUX INJECTION: WASP-121 b ===", flush=True)
    w_rows = pl[pl["pl_name"].astype(str).str.strip() == "WASP-121 b"]
    if len(w_rows):
        p_w = w_rows.iloc[0].to_dict()
        o_w = obs_2m[obs_2m["tic_int"] == int(p_w["tic_int"])].head(2)
        lcs_w = [fetch_spoc_lightcurve(u) for u in o_w["dataURL"]]
        res_w = analyze_transit_morphology(lcs_w, p_w)
        print(
            f"  [REAL WASP-121 b] n_tr={res_w['n_transits']} SNR={res_w['transit_snr']:.1f} depth={res_w['fit_depth_ppm']:.0f}ppm | "
            f"Z_asym={res_w['z_asym_signed']:+.2f} (SAP={res_w['z_asym_sap']:+.2f}, null_max={res_w['null_asym_max']:.2f}) | "
            f"Z_cloak={res_w['z_cloak']:.2f} (null={res_w['null_cloak_max']:.2f}) | Z_cent={res_w['z_cent']:.2f}",
            flush=True,
        )
        # Inject subtle 0.15% Arnold egress tail into real WASP-121 b data!
        dur_d = float(p_w["pl_trandur"]) / 24.0
        lcs_arn = inject_arnold_asymmetric_transit(lcs_w, float(p_w["pl_orbper"]), float(p_w["pl_tranmid"]) + res_w["fit_dt_min"] / 1440.0, dur_d, asym_depth=0.0015)
        res_arn = analyze_transit_morphology(lcs_arn, p_w)
        print(f"  [+0.15% Arnold tail injected] Z_asym={res_arn['z_asym_signed']:+.2f} (SAP={res_arn['z_asym_sap']:+.2f}, null={res_arn['null_asym_max']:.2f})", flush=True)

        # Inject subtle 0.15% Kipping-Teachey cloaking bump inside real WASP-121 b transit!
        lcs_clk = inject_cloaking_pulse_in_transit(lcs_w, float(p_w["pl_orbper"]), float(p_w["pl_tranmid"]) + res_w["fit_dt_min"] / 1440.0, dur_d, cloak_amp=0.0015)
        res_clk = analyze_transit_morphology(lcs_clk, p_w)
        print(f"  [+0.15% Cloaking bump injected] Z_cloak={res_clk['z_cloak']:+.2f} (SAP={res_clk['z_cloak_sap']:+.2f}, null={res_clk['null_cloak_max']:.2f})", flush=True)

        # Mode 2 real + injected Boyajian dip on WASP-121
        dips_real = search_aperiodic_dippers(lcs_w[0], known_planets=[p_w])
        t_inj = float(np.median(lcs_w[0]["time_btjd"])) + 2.5
        lc_dip = inject_boyajian_dip(lcs_w[0], t0_btjd=t_inj, dur_hr=5.0, depth=0.006)
        dips_inj = search_aperiodic_dippers(lc_dip, known_planets=[p_w])
        rec = [d for d in dips_inj if d["vet_pass"] and abs(d["t0_btjd"] - t_inj) < 0.2]
        print(f"  [Mode 2 WASP-121] real_vet_dips={sum(d['vet_pass'] for d in dips_real)} | injected 0.6% 5h Boyajian dip recovered={len(rec)} (Z={rec[0]['z_dip']:.1f} asym={rec[0]['asym_idx']:+.2f})" if rec else f"  [Mode 2] real={len(dips_real)} inj NOT recovered!", flush=True)

    # 3. AU Mic (20-sec cadence) — Hyper-active flaring young M-dwarf!
    print("\n=== 3. REAL FLARE REJECTION + SQUARE-PULSE INJECTION: AU Mic (20-sec SPOC) ===", flush=True)
    au_rows = pl[pl["hostname"].astype(str).str.contains("AU Mic", case=False, na=False)]
    if len(au_rows):
        tic_au = int(au_rows.iloc[0]["tic_int"])
        o_au = obs_20s[obs_20s["tic_int"] == tic_au].head(1)
        if len(o_au):
            lc_au = fetch_spoc_lightcurve(o_au["dataURL"].iloc[0])
            real_pulses = search_non_fred_pulses(lc_au)
            print(f"  [REAL AU Mic 20-sec, sector {lc_au['sector']}] raw bright triggers={len(real_pulses)}, vetted non-FRED={sum(p['vet_pass'] for p in real_pulses)}", flush=True)
            for p in real_pulses[:5]:
                print(f"    t={p['t0_btjd']:.3f} amp={p['amp_pct']:.2f}% Z={p['z_pulse']:.1f} dBIC={p['delta_bic_sq_vs_fred']:+.1f} sym={p['sym_ratio']:.2f} vet={p['vet_pass']}")
            # Inject a 1.5%, 10-min symmetric square optical pulse into real AU Mic 20-sec data!
            t_sq = float(lc_au["time_btjd"][len(lc_au["time_btjd"]) // 4])
            lc_au_inj = inject_square_pulse(lc_au, t0_btjd=t_sq, dur_min=10.0, amp=0.015)
            inj_pulses = search_non_fred_pulses(lc_au_inj)
            rec_sq = [p for p in inj_pulses if p["vet_pass"] and abs(p["t0_btjd"] - t_sq) < 0.03]
            print(f"  [+1.5% 10-min Square Pulse injected into real AU Mic] recovered={len(rec_sq)}" + (f" (Z={rec_sq[0]['z_pulse']:.1f} dBIC={rec_sq[0]['delta_bic_sq_vs_fred']:+.1f} sym={rec_sq[0]['sym_ratio']:.2f})" if rec_sq else ""), flush=True)


if __name__ == "__main__":
    main()
