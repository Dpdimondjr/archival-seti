"""Stage 2 Forensic Auditor + Raw 2D Target Pixel File (TPF) Difference-Image Vetter for tessseti.

Checks:
  1. Mode 1 (Transit Morphology): Top asymmetric (Arnold), cloaking (Kipping-Teachey), and
     variable-depth swarm planets exceeding their own empirical quadrature null + SAP & centroid hygiene.
  2. Mode 2 (Boyajian Aperiodic Dippers): Cross-star same-sector timestamp veto (kills Earthshine/jitter)
     + raw 2D TPF difference-image centroid offset test!
  3. Mode 3 (Non-FRED Symmetric/Square Pulses): Cross-star same-sector timestamp veto
     + raw 2D TPF difference-image PSF-localization & outer-ring streak/asteroid test!
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.mast import TESS_HARD_QUALITY_MASK, fetch_spoc_tpf


def tpf_difference_image_vet(data_url: str, t0_btjd: float, dur_d: float, is_dip: bool) -> dict:
    """Stream raw 2D TPF cutout into memory and compute in-event minus out-of-event difference image metrics."""
    tpf = fetch_spoc_tpf(data_url, timeout=60)
    t = tpf["time_btjd"]
    cube = tpf["flux_cube"].astype(np.float64)
    q = tpf["quality"]
    ap = (tpf["aperture_mask"] & 2) > 0  # optimal SPOC aperture pixels

    ok = ((q & TESS_HARD_QUALITY_MASK) == 0) & np.isfinite(t)
    hw = max(0.55 * dur_d, 0.008)
    oot_lo = max(1.5 * dur_d, 0.04)
    oot_hi = max(5.0 * dur_d, 0.25)

    in_m = ok & (np.abs(t - t0_btjd) <= hw)
    oot_m = ok & (np.abs(t - t0_btjd) >= oot_lo) & (np.abs(t - t0_btjd) <= oot_hi)
    if in_m.sum() < 3 or oot_m.sum() < 10:
        return {"tpf_ok": False, "reason": f"few_cadences({in_m.sum()}/{oot_m.sum()})"}

    img_oot = np.nanmedian(cube[oot_m], axis=0)
    img_in = np.nanmedian(cube[in_m], axis=0)
    # Sign convention: positive diff = signal in the expected direction (dip -> oot - in; pulse -> in - oot)
    diff = (img_oot - img_in) if is_dip else (img_in - img_oot)

    # Measure target PSF peak in OOT image (inside optimal aperture)
    ap_oot = np.where(ap & np.isfinite(img_oot), img_oot, -np.inf)
    ty, tx = np.unravel_index(int(np.argmax(ap_oot)), img_oot.shape)

    # Measure difference-image peak across entire stamp
    d_clean = np.where(np.isfinite(diff), diff, -np.inf)
    dy, dx = np.unravel_index(int(np.argmax(d_clean)), diff.shape)
    peak_offset_px = float(np.hypot(dy - ty, dx - tx))

    # Flux-weighted centroid of top positive pixels in diff image (within 3 px of diff peak)
    yy, xx = np.indices(diff.shape)
    near_pk = (np.hypot(yy - dy, xx - dx) <= 2.5) & np.isfinite(diff) & (diff > 0)
    if near_pk.sum() >= 2:
        w = diff[near_pk]
        cy = float(np.sum(yy[near_pk] * w) / np.sum(w))
        cx = float(np.sum(xx[near_pk] * w) / np.sum(w))
    else:
        cy, cx = float(dy), float(dx)

    near_t = (np.hypot(yy - ty, xx - tx) <= 2.0) & np.isfinite(img_oot) & (img_oot > 0)
    wt = img_oot[near_t]
    tcy = float(np.sum(yy[near_t] * wt) / np.sum(wt))
    tcx = float(np.sum(xx[near_t] * wt) / np.sum(wt))
    centroid_offset_px = float(np.hypot(cy - tcy, cx - tcx))

    # Aperture vs outer-ring check (kills scattered light / passing asteroids / full-frame glints!)
    outer = (~ap) & np.isfinite(diff)
    ap_valid = ap & np.isfinite(diff)
    ap_sum = float(np.sum(diff[ap_valid]))
    ap_mean = float(np.mean(diff[ap_valid])) if ap_valid.sum() else 0.0
    out_mean = float(np.median(diff[outer])) if outer.sum() else 0.0
    out_mad = 1.4826 * float(np.median(np.abs(diff[outer] - out_mean))) if outer.sum() else 1.0
    diff_snr_pk = float((diff[dy, dx] - out_mean) / max(out_mad, 1e-6))
    in_aperture = bool(ap[dy, dx])

    # Verdict classification
    if diff_snr_pk < 4.0:
        verdict = "TPF_NO_LOCALIZED_SIGNAL"
    elif abs(out_mean) > 0.35 * max(abs(ap_mean), 1e-6):
        verdict = "TPF_SCATTERED_LIGHT_OR_BKG"
    elif (not in_aperture) or centroid_offset_px > 0.85 or peak_offset_px > 1.5:
        verdict = f"TPF_OFF_TARGET_BLEND({centroid_offset_px:.2f}px)"
    else:
        verdict = "TPF_ON_TARGET_SURVIVOR!"

    return {
        "tpf_ok": True,
        "peak_offset_px": round(peak_offset_px, 2),
        "centroid_offset_px": round(centroid_offset_px, 2),
        "in_aperture": in_aperture,
        "diff_snr_pk": round(diff_snr_pk, 1),
        "ap_vs_out_ratio": round(ap_mean / max(abs(out_mean), 1e-6), 1),
        "tpf_verdict": verdict,
    }


def main() -> None:
    sdir = Path("outputs/survey")

    # === MODE 1: TRANSIT MORPHOLOGY ===
    m1 = pd.read_csv(sdir / "mode1_morphology.csv")
    print(f"=== MODE 1 (TRANSIT MORPHOLOGY): {len(m1):,} CONFIRMED PLANETS ANALYZED ===", flush=True)
    m1["asym_abs"] = m1["z_asym_signed"].abs()
    m1["asym_excess"] = m1["asym_abs"] - m1["null_asym_max"].fillna(3.0)
    m1["cloak_excess"] = m1["z_cloak"] - m1["null_cloak_max"].fillna(3.0)
    m1["sap_asym_agree"] = (np.sign(m1["z_asym_signed"]) == np.sign(m1["z_asym_sap"])) & (m1["z_asym_sap"].abs() >= 4.0)

    asym_top = m1[
        (m1["asym_abs"] >= 6.0)
        & (m1["asym_excess"] >= 3.0)
        & m1["sap_asym_agree"]
        & (m1["z_cent"].fillna(0) < 5.0)
        & (m1["z_bkg"].fillna(0) < 5.0)
        & (m1["crowdsap"].fillna(1.0) >= 0.70)
        & (m1["z_odd_even"].fillna(0) < 4.0)
    ].sort_values("asym_excess", ascending=False)
    print(f"\n  1A. Top Asymmetric Transits (Arnold / Disintegrating-Tail Candidates): {len(asym_top)} vetted", flush=True)
    if len(asym_top):
        cols = ["pl_name", "n_transits", "transit_snr", "fit_depth_ppm", "z_asym_signed", "z_asym_sap", "null_asym_max", "asym_ppm", "rchi2_depth", "z_cent", "crowdsap"]
        print(asym_top[cols].head(15).to_string(index=False), flush=True)

    cloak_top = m1[
        (m1["z_cloak"] >= 6.0)
        & (m1["cloak_excess"] >= 3.0)
        & (m1["z_cloak_sap"].fillna(0) >= 4.0)
        & (m1["z_cent"].fillna(0) < 5.0)
        & (m1["z_bkg"].fillna(0) < 5.0)
        & (m1["crowdsap"].fillna(1.0) >= 0.70)
    ].sort_values("cloak_excess", ascending=False)
    print(f"\n  1B. Top In-Transit Cloaking / Central Brightening Candidates: {len(cloak_top)} vetted", flush=True)
    if len(cloak_top):
        cols = ["pl_name", "n_transits", "transit_snr", "fit_depth_ppm", "z_cloak", "z_cloak_sap", "null_cloak_max", "z_cent", "crowdsap"]
        print(cloak_top[cols].head(15).to_string(index=False), flush=True)

    var_top = m1[
        (m1["n_transits"] >= 5)
        & (m1["transit_snr"] >= 30.0)
        & (m1["rchi2_depth"] >= 3.5)
        & (m1["z_odd_even"].fillna(0) < 3.5)
        & (m1["z_cent"].fillna(0) < 5.0)
        & (m1["crowdsap"].fillna(1.0) >= 0.80)
    ].sort_values("rchi2_depth", ascending=False)
    print(f"\n  1C. Top Epoch-to-Epoch Variable-Depth Swarm Candidates (non-EB): {len(var_top)} vetted", flush=True)
    if len(var_top):
        cols = ["pl_name", "n_transits", "transit_snr", "fit_depth_ppm", "rchi2_depth", "max_ep_z", "z_odd_even", "z_asym_signed", "z_cent"]
        print(var_top[cols].head(15).to_string(index=False), flush=True)

    # === MODE 2: BOYAJIAN APERIODIC DIPPERS ===
    if (sdir / "mode2_dippers.csv").exists():
        m2 = pd.read_csv(sdir / "mode2_dippers.csv")
        m2v = m2[m2["vet_pass"] == True].copy()
        # Cross-star same-sector timestamp clustering (0.15 d bins) kills spacecraft/Earthshine glitches!
        m2v["tbin"] = (m2v["t0_btjd"] / 0.15).round() * 0.15
        m2v = m2v.merge(m2v.groupby(["sector", "tbin"])["tic_int"].nunique().rename("sec_coinc"), on=["sector", "tbin"])
        m2_clean = m2v[(m2v["sec_coinc"] == 1) & (m2v["crowdsap"].fillna(1.0) >= 0.70)].sort_values("z_dip", ascending=False)
        print(f"\n=== MODE 2 (BOYAJIAN APERIODIC DIPPERS): {len(m2):,} raw -> {len(m2v):,} vet -> {len(m2_clean):,} isolated ===", flush=True)
        m2_audit = []
        for _, r in m2_clean.head(20).iterrows():
            res = tpf_difference_image_vet(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_hr"]) / 24.0, is_dip=True)
            print(
                f"  {r['hostname']:16s} TIC {int(r['tic_int']):10d} S{int(r['sector']):02d} t={r['t0_btjd']:8.3f} "
                f"dur={r['dur_hr']:4.1f}h dep={r['depth_pct']:5.2f}% Z={r['z_dip']:6.1f} asym={r['asym_idx']:+.2f} "
                f"sapR={r['sap_ratio']:.2f} -> {res.get('tpf_verdict', res.get('reason'))} (dr={res.get('centroid_offset_px')}px, snr={res.get('diff_snr_pk')})",
                flush=True,
            )
            m2_audit.append({**r.to_dict(), **res})
        pd.DataFrame(m2_audit).to_csv(sdir / "audit_mode2_tpf.csv", index=False)

    # === MODE 3: NON-FRED SYMMETRIC / SQUARE OPTICAL PULSES ===
    if (sdir / "mode3_pulses.csv").exists():
        m3 = pd.read_csv(sdir / "mode3_pulses.csv")
        m3v = m3[m3["vet_pass"] == True].copy()
        m3v["tbin"] = (m3v["t0_btjd"] / 0.04).round() * 0.04
        m3v = m3v.merge(m3v.groupby(["sector", "tbin"])["tic_int"].nunique().rename("sec_coinc"), on=["sector", "tbin"])
        m3_clean = m3v[(m3v["sec_coinc"] == 1) & (m3v["crowdsap"].fillna(1.0) >= 0.70)].sort_values("delta_bic_sq_vs_fred", ascending=False)
        print(f"\n=== MODE 3 (NON-FRED SQUARE PULSES): {len(m3):,} logged -> {len(m3v):,} vet -> {len(m3_clean):,} isolated ===", flush=True)
        m3_audit = []
        for _, r in m3_clean.head(20).iterrows():
            res = tpf_difference_image_vet(str(r["data_url"]), float(r["t0_btjd"]), float(r["dur_min"]) / 1440.0, is_dip=False)
            print(
                f"  {r['hostname']:16s} TIC {int(r['tic_int']):10d} S{int(r['sector']):02d} ({r['cadence_s']:3.0f}s) t={r['t0_btjd']:8.3f} "
                f"dur={r['dur_min']:4.0f}m amp={r['amp_pct']:5.2f}% Z={r['z_pulse']:5.1f} dBIC={r['delta_bic_sq_vs_fred']:+7.1f} sym={r['sym_ratio']:.2f} "
                f"-> {res.get('tpf_verdict', res.get('reason'))} (dr={res.get('centroid_offset_px')}px, snr={res.get('diff_snr_pk')})",
                flush=True,
            )
            m3_audit.append({**r.to_dict(), **res})
        pd.DataFrame(m3_audit).to_csv(sdir / "audit_mode3_tpf.csv", index=False)


if __name__ == "__main__":
    main()
