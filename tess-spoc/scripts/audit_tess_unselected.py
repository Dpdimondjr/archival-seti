"""Automated Stage 2 Forensic Auditor for the Unselected 35 pc + Weird TOI TESS SPOC Survey.

Runs:
  1. Mode 2A (Asymmetric / Boyajian-Style Isolated Dippers) & Mode 2B (Deepest Quiet-Star Single Dips):
     - Same-sector cross-star timestamp veto (kills Earthshine/jitter)
     - Excludes periodic EBs (is_periodic_eb == False, sec_n_dips <= 2)
     - Raw 2D TPF difference-image localization + SIMBAD object-type lookup!
  2. Mode 3 (Non-FRED Symmetric / Square Optical Pulses on 20-sec & 2-min):
     - Same-sector cross-star timestamp veto
     - Raw 2D TPF localization + automated 7-slice MOVING-ASTEROID TRACKER + SIMBAD lookup!
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import requests

from audit_tess_survey import tpf_difference_image_vet
from tessseti.mast import TESS_HARD_QUALITY_MASK, fetch_spoc_tpf


def query_simbad_tic(tic_int: int) -> str:
    """Fast SIMBAD lookup via Harvard mirror (fallback to CDS) for TIC <id>."""
    adql = f"""
    SELECT TOP 1 b.main_id, b.otype_txt, b.sp_type
    FROM ident i JOIN basic b ON i.oidref = b.oid
    WHERE i.id = 'TIC {int(tic_int)}'
    """
    for url in ("https://simbad.harvard.edu/simbad/sim-tap/sync", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"):
        try:
            r = requests.post(url, data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql}, timeout=12)
            if r.ok:
                data = r.json().get("data", [])
                if data:
                    mid, otype, spt = data[0]
                    return f"{mid} [{otype or '?'} | {spt or '?'}]"
                return "no_simbad_match"
        except Exception:  # noqa: BLE001
            continue
    return "simbad_err"


def check_tpf_asteroid_motion(data_url: str, t0_btjd: float, dur_d: float) -> dict:
    """Run 7-slice 2D TPF motion tracker to separate Solar-System asteroids from stationary on-target pulses."""
    base = tpf_difference_image_vet(data_url, t0_btjd, dur_d, is_dip=False)
    if base.get("tpf_verdict") != "TPF_ON_TARGET_SURVIVOR!":
        return base

    tpf = fetch_spoc_tpf(data_url, timeout=60)
    t = tpf["time_btjd"]
    cube = tpf["flux_cube"].astype(np.float64)
    q = tpf["quality"]
    ap = (tpf["aperture_mask"] & 2) > 0
    ok = ((q & TESS_HARD_QUALITY_MASK) == 0) & np.isfinite(t)

    oot_m = ok & (np.abs(t - t0_btjd) >= max(3.5 * dur_d, 0.08)) & (np.abs(t - t0_btjd) <= max(10.0 * dur_d, 0.35))
    if oot_m.sum() < 10:
        return base
    img_oot = np.nanmedian(cube[oot_m], axis=0)
    ap_oot = np.where(ap & np.isfinite(img_oot), img_oot, -np.inf)
    ty, tx = np.unravel_index(int(np.argmax(ap_oot)), img_oot.shape)

    pre_post_off = 0
    el_pts = []
    for lbl, off, hw in [
        ("PRE2", -2.5 * dur_d, 0.6 * dur_d),
        ("PRE1", -1.2 * dur_d, 0.5 * dur_d),
        ("EARLY", -0.4 * dur_d, 0.35 * dur_d),
        ("LATE", +0.4 * dur_d, 0.35 * dur_d),
        ("POST1", +1.2 * dur_d, 0.5 * dur_d),
        ("POST2", +2.5 * dur_d, 0.6 * dur_d),
    ]:
        sm = ok & (np.abs(t - (t0_btjd + off)) <= max(hw, 0.004))
        if sm.sum() < 2:
            continue
        dimg = np.nanmedian(cube[sm], axis=0) - img_oot
        med_d = float(np.nanmedian(dimg))
        mad_d = 1.4826 * float(np.nanmedian(np.abs(dimg - med_d)))
        d_clean = np.where(np.isfinite(dimg), dimg, -np.inf)
        py, px = np.unravel_index(int(np.argmax(d_clean)), dimg.shape)
        snr = (dimg[py, px] - med_d) / max(mad_d, 1e-6)
        dr = float(np.hypot(py - ty, px - tx))
        if snr >= 7.0:
            if ("PRE" in lbl or "POST" in lbl) and dr >= 1.4:
                pre_post_off += 1
            if lbl in ("EARLY", "LATE"):
                el_pts.append((py, px))

    shift_el = float(np.hypot(el_pts[0][0] - el_pts[1][0], el_pts[0][1] - el_pts[1][1])) if len(el_pts) == 2 else 0.0
    if pre_post_off >= 1 or shift_el >= 1.0:
        base["tpf_verdict"] = f"MOVING_ASTEROID(off={pre_post_off},shift={shift_el:.1f}px)"
    else:
        base["tpf_verdict"] = "STATIONARY_ON_TARGET_SQUARE_PULSE!"
    return base


def main() -> None:
    udir = Path("outputs/unselected")

    # === MODE 2: APERIODIC / BOYAJIAN DIPPERS ===
    if (udir / "unselected_mode2_dippers.csv").exists():
        m2 = pd.read_csv(udir / "unselected_mode2_dippers.csv", low_memory=False)
        m2["tbin"] = (m2["t0_btjd"] / 0.15).round() * 0.15
        m2 = m2.merge(m2.groupby(["sector", "tbin"])["tic_int"].nunique().rename("sec_coinc"), on=["sector", "tbin"])
        m2_aper = m2[
            (m2["is_periodic_eb"] == False)
            & (m2["sec_n_dips"] <= 2)
            & (m2["sec_coinc"] == 1)
            & (m2["crowdsap"].fillna(1.0) >= 0.75)
            & (m2["dip_to_iqr"] >= 6.0)
        ].copy()
        # Count total vetted dip detections per TIC across ALL sectors so multi-sector regular EBs are visible
        m2_aper = m2_aper.merge(m2.groupby("tic_int").size().rename("tot_dips_tic"), on="tic_int")
        m2_iso = m2_aper[m2_aper["tot_dips_tic"] <= 2].copy()

        print(f"=== MODE 2 UNSELECTED DIPPERS: {len(m2):,} total -> {len(m2_aper):,} non-EB isolated -> {len(m2_iso):,} 1-2 dip TICs ===", flush=True)
        print("  By sample_tag:", m2_iso["sample_tag"].value_counts().to_dict(), flush=True)

        # List 2A: Most strongly ASYMMETRIC Boyajian-like isolated dips!
        boyajian = m2_iso[(m2_iso["asym_idx"].abs() >= 0.25) & (m2_iso["dur_hr"] >= 2.5) & (m2_iso["depth_pct"] >= 0.5)].sort_values("z_dip", ascending=False)
        print(f"\n  --- LIST 2A: TOP ASYMMETRIC BOYAJIAN-STYLE ISOLATED DIPPERS ({len(boyajian)} candidates, TPF-auditing top 15) ---", flush=True)
        rows_2a = []
        for _, r in boyajian.head(15).iterrows():
            res = tpf_difference_image_vet(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_hr"]) / 24.0, is_dip=True)
            sim = query_simbad_tic(int(r["tic_int"])) if res.get("tpf_verdict") == "TPF_ON_TARGET_SURVIVOR!" else ""
            print(
                f"    [{r['sample_tag']:18s}] TIC {int(r['tic_int']):10d} d={r['dist_pc']:5.1f}pc S{int(r['sector']):02d} "
                f"t={r['t0_btjd']:8.3f} dur={r['dur_hr']:4.1f}h dep={r['depth_pct']:5.2f}% (x{r['dip_to_iqr']:4.1f}IQR) "
                f"Z={r['z_dip']:6.1f} asym={r['asym_idx']:+.2f} -> {res.get('tpf_verdict')} (dr={res.get('centroid_offset_px')}px) {sim}",
                flush=True,
            )
            rows_2a.append({**r.to_dict(), **res, "simbad": sim})
        pd.DataFrame(rows_2a).to_csv(udir / "audit_unselected_mode2a_boyajian.csv", index=False)

        # List 2B: Deepest isolated single-transit / aperiodic dips on quiet UNSELECTED_50PC & SINGLE_TRANSIT/APC stars!
        quiet_deep = m2_iso[
            (m2_iso["sample_tag"].isin(["UNSELECTED_50PC", "SINGLE_TRANSIT_TOI", "TOI_APC"]))
            & (m2_iso["dip_to_iqr"] >= 8.0)
            & (m2_iso["depth_pct"] >= 0.5)
        ].sort_values("z_dip", ascending=False)
        print(f"\n  --- LIST 2B: TOP DEEPEST ISOLATED SINGLE DIPS ON QUIET 35pc / SINGLE-TRANSIT / APC STARS ({len(quiet_deep)} cands, TPF-auditing top 15) ---", flush=True)
        rows_2b = []
        for _, r in quiet_deep.head(15).iterrows():
            res = tpf_difference_image_vet(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_hr"]) / 24.0, is_dip=True)
            sim = query_simbad_tic(int(r["tic_int"])) if res.get("tpf_verdict") == "TPF_ON_TARGET_SURVIVOR!" else ""
            print(
                f"    [{r['sample_tag']:18s}] TIC {int(r['tic_int']):10d} d={r['dist_pc']:5.1f}pc S{int(r['sector']):02d} "
                f"t={r['t0_btjd']:8.3f} dur={r['dur_hr']:4.1f}h dep={r['depth_pct']:5.2f}% (x{r['dip_to_iqr']:4.1f}IQR) "
                f"Z={r['z_dip']:6.1f} asym={r['asym_idx']:+.2f} -> {res.get('tpf_verdict')} (dr={res.get('centroid_offset_px')}px) {sim}",
                flush=True,
            )
            rows_2b.append({**r.to_dict(), **res, "simbad": sim})
        pd.DataFrame(rows_2b).to_csv(udir / "audit_unselected_mode2b_quiet_dips.csv", index=False)

    # === MODE 3: NON-FRED SYMMETRIC / SQUARE OPTICAL PULSES ===
    if (udir / "unselected_mode3_pulses.csv").exists():
        m3 = pd.read_csv(udir / "unselected_mode3_pulses.csv", low_memory=False)
        m3["tbin"] = (m3["t0_btjd"] / 0.04).round() * 0.04
        m3 = m3.merge(m3.groupby(["sector", "tbin"])["tic_int"].nunique().rename("sec_coinc"), on=["sector", "tbin"])
        m3c = m3[
            (m3["sec_coinc"] == 1)
            & (m3["crowdsap"].fillna(1.0) >= 0.75)
            & (m3["pulse_to_iqr"] >= 6.0)
            & (m3["delta_bic_sq_vs_fred"] >= 25.0)
            & (m3["sym_ratio"] >= 0.50)
        ].sort_values("delta_bic_sq_vs_fred", ascending=False)
        print(f"\n=== MODE 3 UNSELECTED NON-FRED SQUARE PULSES: {len(m3):,} vetted -> {len(m3c):,} isolated high-contrast (TPF+Asteroid auditing top 25) ===", flush=True)
        rows_3 = []
        for _, r in m3c.head(25).iterrows():
            res = check_tpf_asteroid_motion(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_min"]) / 1440.0)
            sim = query_simbad_tic(int(r["tic_int"])) if res.get("tpf_verdict") == "STATIONARY_ON_TARGET_SQUARE_PULSE!" else ""
            print(
                f"    [{r['sample_tag']:18s}] TIC {int(r['tic_int']):10d} d={r['dist_pc']:5.1f}pc S{int(r['sector']):02d} ({r['cadence_s']:3.0f}s) "
                f"t={r['t0_btjd']:8.3f} dur={r['dur_min']:4.0f}m amp={r['loc_amp_pct']:5.2f}% (x{r['pulse_to_iqr']:4.1f}IQR) "
                f"dBIC={r['delta_bic_sq_vs_fred']:+7.1f} sym={r['sym_ratio']:.2f} -> {res.get('tpf_verdict')} (dr={res.get('centroid_offset_px')}px) {sim}",
                flush=True,
            )
            rows_3.append({**r.to_dict(), **res, "simbad": sim})
        pd.DataFrame(rows_3).to_csv(udir / "audit_unselected_mode3_pulses.csv", index=False)


if __name__ == "__main__":
    main()
