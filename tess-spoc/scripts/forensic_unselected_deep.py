"""Deep high-resolution profile & stellar-property forensic inspection of:
  1. All 15 Mode 3 STATIONARY_ON_TARGET_SQUARE_PULSE! survivors (PDC + SAP + BKG + Teff + flare-rate check!)
  2. Top 10 Mode 2A/2B asymmetric Boyajian & quiet 35 pc dippers (PDC + SAP + multi-sector check + Teff!)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.mast import fetch_spoc_lightcurve


def inspect_profile(url: str, t0: float, dur_d: float, is_dip: bool) -> dict:
    lc = fetch_spoc_lightcurve(url, timeout=45)
    t, f, fs, bkg = lc["time_btjd"], lc["flux_pdc"], lc["flux_sap"], lc["sap_bkg"]
    # Count how many >2% brightening flares occur across the ENTIRE sector (immediately tags hyper-active flare stars!)
    med_all = float(np.nanmedian(f))
    p16, p84 = np.nanpercentile(f / med_all, [16, 84])
    iqr_pct = float(50.0 * (p84 - p16))
    # Count distinct >1.5% brightening peaks across the sector
    hi = (f / med_all - 1.0) > max(0.015, 5.0 * iqr_pct / 100.0)
    n_flares_sector = int(np.sum(np.diff(hi.astype(int)) == 1))

    # Local 16-bin profile across [-2.0*dur, +2.0*dur]
    hw = max(2.0 * dur_d, 0.03)
    m = np.abs(t - t0) <= hw
    oot = (np.abs(t - t0) >= max(2.2 * dur_d, 0.05)) & (np.abs(t - t0) <= max(6.0 * dur_d, 0.25))
    b_pdc = float(np.nanmedian(f[oot])) if oot.sum() >= 10 else med_all
    b_sap = float(np.nanmedian(fs[oot])) if oot.sum() >= 10 else float(np.nanmedian(fs))
    b_bkg = float(np.nanmedian(bkg[oot])) if oot.sum() >= 10 else float(np.nanmedian(bkg))

    edges = np.linspace(-hw, hw, 17)
    dt = t[m] - t0
    pdc_bins, sap_bins, bkg_bins = [], [], []
    for i in range(16):
        bm = (dt >= edges[i]) & (dt < edges[i + 1])
        if bm.sum():
            pdc_bins.append(round(100.0 * (float(np.nanmedian(f[m][bm])) - b_pdc) / b_pdc, 2))
            sap_bins.append(round(100.0 * (float(np.nanmedian(fs[m][bm])) - b_sap) / b_sap, 2))
            bkg_bins.append(round(float(np.nanmedian(bkg[m][bm]) - b_bkg), 1))
        else:
            pdc_bins.append(None)
            sap_bins.append(None)
            bkg_bins.append(None)

    # Check if there is a classic exponential flare tail out to +4*dur (or pre-flare rise!)
    tail_m = (t > t0 + 0.8 * dur_d) & (t <= t0 + 3.5 * dur_d)
    pre_m = (t >= t0 - 3.5 * dur_d) & (t < t0 - 0.8 * dur_d)
    tail_exc = round(100.0 * (float(np.nanmedian(f[tail_m])) - b_pdc) / b_pdc, 2) if tail_m.sum() >= 5 else 0.0
    pre_exc = round(100.0 * (float(np.nanmedian(f[pre_m])) - b_pdc) / b_pdc, 2) if pre_m.sum() >= 5 else 0.0

    # Also check exact 20-sec peak value inside [-0.5*dur, +0.5*dur] vs median plateau (flat-top vs sharp flare cusp!)
    core_m = np.abs(t - t0) <= 0.45 * dur_d
    if core_m.sum() >= 5:
        core_rel = 100.0 * (f[core_m] - b_pdc) / b_pdc
        p50_c, p95_c, max_c = float(np.nanpercentile(core_rel, 50)), float(np.nanpercentile(core_rel, 95)), float(np.nanmax(core_rel))
        cusp_ratio = max_c / max(p50_c, 0.05) if not is_dip else float(np.nanmin(core_rel)) / min(p50_c, -0.05)
    else:
        p50_c, max_c, cusp_ratio = 0.0, 0.0, 0.0

    return {
        "n_flares_sector": n_flares_sector,
        "iqr_pct": round(iqr_pct, 3),
        "pre_exc": pre_exc,
        "tail_exc": tail_exc,
        "core_med": round(p50_c, 2),
        "core_max": round(max_c, 2),
        "cusp_ratio": round(cusp_ratio, 2),
        "pdc16": pdc_bins,
        "sap16": sap_bins,
        "bkg16": bkg_bins,
    }


def main() -> None:
    udir = Path("outputs/unselected")
    a3 = pd.read_csv(udir / "audit_unselected_mode3_pulses.csv")
    surv3 = a3[a3["tpf_verdict"] == "STATIONARY_ON_TARGET_SQUARE_PULSE!"].sort_values("teff", ascending=False)
    print(f"=== DEEP PROFILE AUDIT: ALL {len(surv3)} MODE 3 STATIONARY_ON_TARGET_SQUARE_PULSE! SURVIVORS (HOTTEST Teff FIRST!) ===", flush=True)
    for _, r in surv3.iterrows():
        info = inspect_profile(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_min"]) / 1440.0, is_dip=False)
        print(
            f"\n  TIC {int(r['tic_int']):10d} [{r['sample_tag']}] d={r['dist_pc']:5.1f}pc Tmag={r['tmag']:4.1f} Teff={r['teff']:5.0f}K | "
            f"S{int(r['sector']):02d} ({r['cadence_s']:.0f}s) t={r['t0_btjd']:.4f} dur={r['dur_min']:.0f}m amp={r['loc_amp_pct']:.2f}% dBIC={r['delta_bic_sq_vs_fred']:+.1f} sym={r['sym_ratio']:.2f} dr={r['centroid_offset_px']}px",
            flush=True,
        )
        print(
            f"    sec_flares={info['n_flares_sector']} iqr={info['iqr_pct']}% | pre={info['pre_exc']:+.2f}% tail={info['tail_exc']:+.2f}% | "
            f"core_med={info['core_med']:+.2f}% core_max={info['core_max']:+.2f}% cusp={info['cusp_ratio']:.2f}x",
            flush=True,
        )
        print(f"    PDC16: {info['pdc16']}", flush=True)
        print(f"    SAP16: {info['sap16']}", flush=True)

    # Now inspect top Mode 2A asymmetric Boyajian dippers + top 2B quiet 35 pc single dips!
    a2a = pd.read_csv(udir / "audit_unselected_mode2a_boyajian.csv")
    a2b = pd.read_csv(udir / "audit_unselected_mode2b_quiet_dips.csv")
    comb2 = pd.concat([a2a.head(10), a2b[a2b["sample_tag"] == "UNSELECTED_50PC"].head(6)], ignore_index=True).drop_duplicates(["tic_int", "sector", "t0_btjd"])
    print(f"\n{'='*90}\nDEEP PROFILE AUDIT: TOP {len(comb2)} MODE 2A/2B ASYMMETRIC & QUIET 35 PC DIPPERS\n{'='*90}", flush=True)
    for _, r in comb2.iterrows():
        info = inspect_profile(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_hr"]) / 24.0, is_dip=True)
        print(
            f"\n  TIC {int(r['tic_int']):10d} [{r['sample_tag']:18s}] TOI={str(r['toi_id']):8s} d={r['dist_pc']:5.1f}pc Tmag={r['tmag']:4.1f} Teff={r['teff']:5.0f}K | "
            f"S{int(r['sector']):02d} t={r['t0_btjd']:.4f} dur={r['dur_hr']:.1f}h dep={r['depth_pct']:.2f}% Z={r['z_dip']:.1f} asym={r['asym_idx']:+.2f} dr={r['centroid_offset_px']}px",
            flush=True,
        )
        print(f"    PDC16: {info['pdc16']}", flush=True)
        print(f"    SAP16: {info['sap16']}", flush=True)
        print(f"    BKG16: {info['bkg16']}", flush=True)


if __name__ == "__main__":
    main()
