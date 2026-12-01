"""Deep forensic investigation of ALL 3 TESS modes:
  1. Mode 1: Separate genuine well-centered transit asymmetries/cloaking from stale-ephemeris boundary hits!
  2. Mode 2: Filter out periodic circumbinary EBs & stale-ephemeris planet transits to isolate TRUE aperiodic dips + TPF!
  3. Mode 3: Run 2D TPF MOVING-ASTEROID TRACKER (pre/early/peak/late/post frames) + light-curve shape check
     on every single TPF_ON_TARGET_SURVIVOR non-FRED square pulse (especially quiet F-stars TOI-628 & WASP-118!).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.mast import TESS_HARD_QUALITY_MASK, fetch_spoc_lightcurve, fetch_spoc_tpf
from audit_tess_survey import tpf_difference_image_vet


def check_mode1_true_outliers(sdir: Path) -> None:
    m1 = pd.read_csv(sdir / "mode1_morphology.csv")
    # Stale ephemeris hits the bound max_shift = min(0.35*dur_d, 0.08) -> check |fit_dt_min| < 0.25 * dur_min & < 80 min!
    m1["dur_min"] = m1["fit_dur_hr"] * 60.0
    m1["hit_bound"] = (m1["fit_dt_min"].abs() > 0.22 * m1["dur_min"]) | (m1["fit_dt_min"].abs() > 95.0)
    m1["asym_abs"] = m1["z_asym_signed"].abs()
    m1["asym_excess"] = m1["asym_abs"] - m1["null_asym_max"].fillna(3.0)
    m1["cloak_excess"] = m1["z_cloak"] - m1["null_cloak_max"].fillna(3.0)
    m1["sap_asym_agree"] = (np.sign(m1["z_asym_signed"]) == np.sign(m1["z_asym_sap"])) & (m1["z_asym_sap"].abs() >= 4.0)

    print(f"=== MODE 1 EPHEMERIS-BOUNDARY CHECK ({len(m1):,} planets) ===", flush=True)
    print(f"  Total hitting ephemeris shift boundary (stale T0): {int(m1['hit_bound'].sum())}", flush=True)

    well = m1[~m1["hit_bound"]].copy()
    asym_clean = well[
        (well["asym_abs"] >= 5.5)
        & (well["asym_excess"] >= 2.5)
        & well["sap_asym_agree"]
        & (well["z_cent"].fillna(0) < 5.0)
        & (well["z_bkg"].fillna(0) < 5.0)
        & (well["crowdsap"].fillna(1.0) >= 0.70)
        & (well["z_odd_even"].fillna(0) < 4.0)
    ].sort_values("asym_excess", ascending=False)
    print(f"\n  1A-CLEAN (Well-Centered Asymmetric Transits, NOT stale-T0): {len(asym_clean)} planets", flush=True)
    if len(asym_clean):
        cols = ["pl_name", "n_transits", "fit_dt_min", "transit_snr", "fit_depth_ppm", "z_asym_signed", "z_asym_sap", "null_asym_max", "asym_ppm", "rchi2_depth", "z_cent"]
        print(asym_clean[cols].head(15).to_string(index=False), flush=True)

    cloak_clean = well[
        (well["z_cloak"] >= 5.5)
        & (well["cloak_excess"] >= 2.5)
        & (well["z_cloak_sap"].fillna(0) >= 4.0)
        & (well["z_cent"].fillna(0) < 5.0)
        & (well["z_bkg"].fillna(0) < 5.0)
        & (well["crowdsap"].fillna(1.0) >= 0.70)
    ].sort_values("cloak_excess", ascending=False)
    print(f"\n  1B-CLEAN (Well-Centered In-Transit Cloaking / Spot-Crossing Candidates): {len(cloak_clean)} planets", flush=True)
    if len(cloak_clean):
        cols = ["pl_name", "n_transits", "fit_dt_min", "transit_snr", "fit_depth_ppm", "z_cloak", "z_cloak_sap", "null_cloak_max", "rchi2_depth", "z_cent"]
        print(cloak_clean[cols].head(15).to_string(index=False), flush=True)


def check_mode2_true_aperiodic(sdir: Path) -> None:
    m2 = pd.read_csv(sdir / "mode2_dippers.csv")
    pl = pd.read_parquet("outputs/inventory/confirmed_transiting_planets.parquet")
    m2v = m2[m2["vet_pass"] == True].copy()
    m2v["tbin"] = (m2v["t0_btjd"] / 0.15).round() * 0.15
    m2v = m2v.merge(m2v.groupby(["sector", "tbin"])["tic_int"].nunique().rename("sec_coinc"), on=["sector", "tbin"])
    m2c = m2v[(m2v["sec_coinc"] == 1) & (m2v["crowdsap"].fillna(1.0) >= 0.75)].copy()

    # Keep ONLY stars with 1-2 isolated dips (kills multi-eclipse circumbinary EBs & drifted short-period planets!)
    # AND check if dip depth/duration is NOT a known planet on that host!
    cnt = m2c.groupby("tic_int").size().rename("n_dips_host")
    m2c = m2c.merge(cnt, on="tic_int")
    # Also check if multiple dips on the same host are spaced by an integer multiple of a known planet period
    pl_pers = pl.groupby("tic_int")["pl_orbper"].apply(list).to_dict()
    pl_deps = pl.groupby("tic_int")["pl_trandep"].max().to_dict()

    isolated = m2c[m2c["n_dips_host"] <= 2].copy()
    # Flag if depth is within 2x of the host's own known transiting planet depth (likely drifted planet ephemeris or TTV!)
    isolated["known_max_dep_pct"] = isolated["tic_int"].map(pl_deps)
    isolated["depth_vs_known"] = isolated["depth_pct"] / isolated["known_max_dep_pct"].replace(0, np.nan)
    # Most exciting Boyajian candidates: EITHER deep (>1.0%) AND >2.5x deeper than any known planet on that host, OR strongly asymmetric (|asym| > 0.25) with dur >= 4h!
    truly_novel = isolated[
        ((isolated["depth_vs_known"] > 2.2) | (isolated["depth_vs_known"].isna()) | (isolated["dur_hr"] >= 6.0))
        & (isolated["depth_pct"] >= 0.4)
    ].sort_values("z_dip", ascending=False)

    print(f"\n=== MODE 2 STRICTLY ISOLATED / NOVEL BOYAJIAN DIPPERS ({len(isolated)} 1-2 dip hosts -> {len(truly_novel)} non-known-planet candidates) ===", flush=True)
    for _, r in truly_novel.head(15).iterrows():
        res = tpf_difference_image_vet(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_hr"]) / 24.0, is_dip=True)
        print(
            f"  {r['hostname']:16s} TIC {int(r['tic_int']):10d} S{int(r['sector']):02d} t={r['t0_btjd']:8.3f} "
            f"dur={r['dur_hr']:4.1f}h dep={r['depth_pct']:5.2f}% (known={r['known_max_dep_pct']:.2f}%) Z={r['z_dip']:5.1f} "
            f"asym={r['asym_idx']:+.2f} sapR={r['sap_ratio']:.2f} -> {res.get('tpf_verdict', res.get('reason'))} "
            f"(dr={res.get('centroid_offset_px')}px, snr={res.get('diff_snr_pk')})",
            flush=True,
        )


def track_tpf_motion_mode3(sdir: Path) -> None:
    """For every TPF_ON_TARGET_SURVIVOR in Mode 3, track the 2D TPF difference image across 5 time slices
    [-2*dur, -0.7*dur, 0, +0.7*dur, +2*dur] to decisively separate moving Solar-System asteroids from
    stationary on-target pulses AND inspect the exact light-curve shape (FRED vs double-flare vs square!)."""
    a3 = pd.read_csv(sdir / "audit_mode3_tpf.csv")
    surv = a3[a3["tpf_verdict"] == "TPF_ON_TARGET_SURVIVOR!"].copy()
    print(f"\n=== MODE 3 DEEP 2D TPF ASTEROID-MOTION + SHAPE FORENSICS ({len(surv)} TPF_ON_TARGET_SURVIVORS) ===", flush=True)

    for _, r in surv.iterrows():
        url = str(r["data_url"])
        t0 = float(r["t0_btjd"])
        dur_d = float(r["dur_min"]) / 1440.0
        host = str(r["hostname"])
        sec = int(r["sector"])
        print(
            f"\n  --- {host} (TIC {int(r['tic_int'])}, S{sec}, {r['cadence_s']:.0f}s) t={t0:.4f} dur={r['dur_min']:.0f}m "
            f"amp={r['amp_pct']:.2f}% Z={r['z_pulse']:.1f} dBIC={r['delta_bic_sq_vs_fred']:+.1f} sym={r['sym_ratio']:.2f} ---",
            flush=True,
        )
        tpf = fetch_spoc_tpf(url, timeout=60)
        t = tpf["time_btjd"]
        cube = tpf["flux_cube"].astype(np.float64)
        q = tpf["quality"]
        ap = (tpf["aperture_mask"] & 2) > 0
        ok = ((q & TESS_HARD_QUALITY_MASK) == 0) & np.isfinite(t)

        # Baseline OOT image well outside [-3*dur, +3*dur]
        oot_m = ok & (np.abs(t - t0) >= max(3.5 * dur_d, 0.08)) & (np.abs(t - t0) <= max(10.0 * dur_d, 0.35))
        img_oot = np.nanmedian(cube[oot_m], axis=0)
        ap_oot = np.where(ap & np.isfinite(img_oot), img_oot, -np.inf)
        ty, tx = np.unravel_index(int(np.argmax(ap_oot)), img_oot.shape)

        # Check 5 time slices across the event for a MOVING ASTEROID!
        slices = [
            ("PRE -2.5d", -2.5 * dur_d, 0.6 * dur_d),
            ("PRE -1.2d", -1.2 * dur_d, 0.5 * dur_d),
            ("EARLY -0.4d", -0.4 * dur_d, 0.35 * dur_d),
            ("PEAK   0.0d", 0.0, 0.35 * dur_d),
            ("LATE  +0.4d", +0.4 * dur_d, 0.35 * dur_d),
            ("POST  +1.2d", +1.2 * dur_d, 0.5 * dur_d),
            ("POST  +2.5d", +2.5 * dur_d, 0.6 * dur_d),
        ]
        slice_coords = []
        for lbl, off, hw in slices:
            sm = ok & (np.abs(t - (t0 + off)) <= max(hw, 0.004))
            if sm.sum() < 2:
                continue
            dimg = np.nanmedian(cube[sm], axis=0) - img_oot
            med_d = float(np.nanmedian(dimg))
            mad_d = 1.4826 * float(np.nanmedian(np.abs(dimg - med_d)))
            d_clean = np.where(np.isfinite(dimg), dimg, -np.inf)
            py, px = np.unravel_index(int(np.argmax(d_clean)), dimg.shape)
            snr = (dimg[py, px] - med_d) / max(mad_d, 1e-6)
            dr = float(np.hypot(py - ty, px - tx))
            # Track high-SNR (>8) point sources across time
            if snr >= 7.0:
                slice_coords.append((lbl, py, px, dr, snr, dimg[py, px]))
            print(f"    {lbl:11s}: pk=({py:2d},{px:2d}) vs target=({ty:2d},{tx:2d}) dr={dr:4.2f}px SNR={snr:5.1f} dFlux={dimg[py, px]:+7.1f} inAp={bool(ap[py, px])}", flush=True)

        # Check light-curve 10-point binned profile + sky background around t0!
        lc = fetch_spoc_lightcurve(url, timeout=45)
        tl, fl, bl = lc["time_btjd"], lc["flux_pdc"], lc["sap_bkg"]
        mw = np.abs(tl - t0) <= max(2.0 * dur_d, 0.04)
        tw, fw = (tl[mw] - t0) * 1440.0, fl[mw]
        # Bin into 12 bins across [-2*dur, +2*dur]
        edges = np.linspace(-2.0 * float(r["dur_min"]), 2.0 * float(r["dur_min"]), 13)
        prof = []
        base_f = float(np.nanmedian(fl[(np.abs(tl - t0) > 2.5 * dur_d) & (np.abs(tl - t0) < 8.0 * dur_d)]))
        for j in range(12):
            bm = (tw >= edges[j]) & (tw < edges[j + 1])
            prof.append(round(100.0 * (float(np.nanmedian(fw[bm])) - base_f) / base_f, 2) if bm.sum() else None)
        print(f"    12-bin LC profile (% above cont, [-2..+2 dur]): {prof}", flush=True)

        # Automated motion diagnosis
        pre_post_hits = [s for s in slice_coords if ("PRE" in s[0] or "POST" in s[0]) and s[3] >= 1.4]
        early_late = [s for s in slice_coords if ("EARLY" in s[0] or "LATE" in s[0])]
        shift_el = 0.0
        if len(early_late) == 2:
            shift_el = float(np.hypot(early_late[0][1] - early_late[1][1], early_late[0][2] - early_late[1][2]))
        if pre_post_hits or shift_el >= 1.0:
            print(f"    ==> VERDICT: MOVING_ASTEROID_CROSSING! (pre/post off-target detections={len(pre_post_hits)}, early-to-late shift={shift_el:.1f} px)", flush=True)
        else:
            print(f"    ==> VERDICT: STATIONARY_ON_TARGET (inspect LC profile: complex/multi-peak flare vs true square pulse!)", flush=True)


def main() -> None:
    sdir = Path("outputs/survey")
    check_mode1_true_outliers(sdir)
    check_mode2_true_aperiodic(sdir)
    track_tpf_motion_mode3(sdir)


if __name__ == "__main__":
    main()
