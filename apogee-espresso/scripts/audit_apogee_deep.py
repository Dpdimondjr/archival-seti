"""Automated Stage 2 Forensic Auditor for APOGEE DR17 Deep High-Value Survey.

Upgrades over Track 1 auditor (incorporating every artifact mode uncovered in Track 1):
  1. Exact rest-frame (w_rest_A), topocentric (w_topo_A), and plate-mate clustering
  2. Known astrophysical near-IR emission line catalog (Brackett H I Br11-Br20, [Fe II], Fe II, He I, H2)
     - Note: Genuine narrow emission stars (Be/YSO/symbiotic/HII) serve as a built-in astrophysical control!
  3. Native apVisit flat-top boxcar detector (kills 2-col apFlat gain defects like fiber 28 col 605-606)
  4. Native apVisit odd/even dither-sawtooth detector (kills single-dither CRs smeared by apStar)
  5. Raw 500s ap1D multi-exposure persistence + adjacent fiber (+-1) saturation-bloom check
  6. Automated same-fiber control-star verification via SDSS SkyServer for any surviving ap1D spike!
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from lasertomo.apogee import fetch_apstar

C_KMS = 299792.458
SDSS_SQL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"

# Vacuum wavelengths (Angstroms) of common astrophysical H-band emission lines
ASTRO_LINES_VAC_A: list[tuple[str, float]] = [
    ("Br20", 15196.0),
    ("Br19", 15264.7),
    ("[FeII]15339", 15338.9),
    ("Br18", 15346.0),
    ("Br17", 15443.1),
    ("Br16", 15560.7),
    ("Br15", 15705.0),
    ("FeII15760", 15760.0),
    ("Br14", 15884.9),
    ("[FeII]15999", 15999.1),
    ("Br13", 16113.7),
    ("Br12", 16411.7),
    ("[FeII]16440", 16440.0),
    ("[FeII]16642", 16642.2),
    ("[FeII]16773", 16773.4),
    ("Br11", 16811.1),
    ("FeII16878", 16877.8),
    ("H2_1-0S(1)bg", 16877.6),
]


def match_astro_line(w_rest_A: float, tol_kms: float = 150.0) -> str:
    best = ""
    best_dv = 1e9
    for name, lam in ASTRO_LINES_VAC_A:
        dv = abs(w_rest_A - lam) / lam * C_KMS
        if dv < tol_kms and dv < best_dv:
            best_dv = dv
            best = f"{name}({dv:+.0f}km/s)"
    return best


def _chip_letter(wave_A: float) -> str:
    if wave_A < 15810.0:
        return "c"
    if wave_A < 16440.0:
        return "b"
    return "a"


def check_apvisit_and_ap1d(tel: str, fld: str, plate: str, mjd: int, fib: int, w_topo: float) -> dict:
    """Inspect native apVisit (boxcar + dither sawtooth) and all 500s ap1D exposures (+ fiber +-1 bloom)."""
    prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
    exp_dir = "apogee-s" if tel == "lco25m" else "apogee-n"
    exp_pre = "as1D" if tel == "lco25m" else "ap1D"
    u_vis = (
        f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/"
        f"{tel}/{fld}/{plate}/{mjd}/{prefix_v}-dr17-{plate}-{mjd}-{fib:03d}.fits"
    )
    rv = requests.get(u_vis, timeout=45)
    rv.raise_for_status()

    chip_map = {"a": 0, "b": 1, "c": 2}
    chip = _chip_letter(w_topo)
    ci = chip_map[chip]

    frames: list[int] = []
    with fits.open(io.BytesIO(rv.content)) as hv:
        h0 = hv[0].header
        wv = hv[4].data[ci]
        fv = hv[1].data[ci]
        mv = hv[3].data[ci]
        pv = int(np.argmin(np.abs(wv - w_topo)))
        bgv = float(np.nanmedian(fv[max(0, pv - 30) : min(len(fv), pv + 31)]))
        seg = fv[max(0, pv - 4) : min(len(fv), pv + 5)].astype(float)
        mseg = mv[max(0, pv - 4) : min(len(fv), pv + 5)]
        rel = (seg - bgv) / max(bgv, 1e-12)

        # 1) Dither sawtooth check: compare odd vs even interleaved pixel medians near peak (central 5 px)
        core5 = rel[2:7] if len(rel) == 9 else rel
        even_exc = float(np.max(core5[0::2])) if len(core5) >= 3 else 0.0
        odd_exc = float(np.max(core5[1::2])) if len(core5) >= 3 else 0.0
        hi_par = max(even_exc, odd_exc)
        lo_par = min(even_exc, odd_exc)
        is_sawtooth = bool(hi_par > 0.08 and lo_par < 0.25 * hi_par)

        # 2) Flat-top 4-pixel boxcar check (like apo25m f028 col 605-606 apFlat defect!)
        # A 4-px flat-top boxcar has 4 consecutive pixels within 25% of max, flanked by vertical cliffs < 20% of max!
        is_boxcar = False
        if len(rel) == 9 and np.max(rel) > 0.08:
            pk = float(np.max(rel))
            above_half = np.flatnonzero(rel >= 0.65 * pk)
            if len(above_half) == 4 and (above_half[-1] - above_half[0] == 3):
                left_i, right_i = int(above_half[0]) - 1, int(above_half[-1]) + 1
                if left_i >= 0 and right_i < len(rel):
                    top_std = float(np.std(rel[above_half]) / pk)
                    if top_std < 0.12 and rel[left_i] < 0.25 * pk and rel[right_i] < 0.25 * pk:
                        is_boxcar = True

        for k in h0.keys():
            if k.startswith("FRAME") and str(h0[k]).strip().isdigit() and int(h0[k]) > 0:
                frames.append(int(h0[k]))
    frames.sort()

    n_tot = 0
    n_pos = 0
    adj_bloom = False
    adj_ratio = 0.0
    for fr in frames[:8]:
        u1 = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/{exp_dir}/{mjd}/{exp_pre}-{chip}-{fr:08d}.fits"
        r1 = requests.get(u1, timeout=45)
        if not r1.ok:
            continue
        n_tot += 1
        with fits.open(io.BytesIO(r1.content)) as h1:
            row_t = 300 - fib
            w1 = h1[4].data[row_t]
            f1 = h1[1].data[row_t]
            e1 = h1[2].data[row_t]
            p1 = int(np.argmin(np.abs(w1 - w_topo)))
            bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
            mad1 = float(1.4826 * np.nanmedian(np.abs(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)] - bg1)))
            sig1 = max(mad1, float(e1[p1]) if np.isfinite(e1[p1]) and e1[p1] > 0 else 1.0, 1.0)
            pk1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]) - bg1)
            if pk1 / sig1 >= 3.5:
                n_pos += 1
            for af in (fib - 1, fib + 1):
                if 1 <= af <= 300:
                    fa = h1[1].data[300 - af]
                    ma = h1[3].data[300 - af]
                    bga = float(np.nanmedian(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)]))
                    if bg1 > 0 and bga / bg1 > adj_ratio:
                        adj_ratio = bga / bg1
                    sega = fa[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                    msega = ma[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                    mada = float(1.4826 * np.nanmedian(np.abs(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)] - bga)))
                    if (bga > 5.0 * max(bg1, 1.0) and (np.any(sega <= 0.1 * bga) or np.any(msega & 7))) or (
                        float(np.nanmax(sega - bga)) > 6.0 * max(mada, 1.0)
                    ):
                        adj_bloom = True

    return {
        "chip": chip,
        "pv": pv,
        "apVisit_peak_pct": round(100.0 * float(np.max(rel)), 1) if len(rel) else 0.0,
        "apVisit_mask_or": int(np.bitwise_or.reduce(mseg)) if len(mseg) else 0,
        "is_sawtooth": is_sawtooth,
        "is_boxcar": is_boxcar,
        "ap1d_pos": n_pos,
        "ap1d_tot": n_tot,
        "adj_bloom": adj_bloom,
        "adj_ratio": round(adj_ratio, 1),
    }


def check_same_fiber_controls(tel: str, fib: int, mjd: int, plate: str, chip: str, pv: int) -> tuple[int, int]:
    """Query up to 3 unrelated stars on the exact same (telescope, fiber) near MJD and check pixel pv."""
    chip_map = {"a": 0, "b": 1, "c": 2}
    ci = chip_map[chip]
    sql = (
        f"SELECT TOP 4 apogee_id, plate, mjd, field, snr FROM apogeeVisit "
        f"WHERE telescope='{tel}' AND fiberid={fib} AND mjd BETWEEN {mjd - 10} AND {mjd + 10} "
        f"AND plate!='{plate}' AND snr>60 ORDER BY ABS(mjd-{mjd}) ASC"
    )
    try:
        r = requests.get(SDSS_SQL, params={"cmd": sql, "format": "json"}, timeout=45)
        r.raise_for_status()
        rows = r.json()[0].get("Rows", [])
    except Exception:
        return 0, 0

    prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
    n_chk = 0
    n_rep = 0
    for row in rows[:3]:
        pl = str(row["plate"]).strip()
        mj = int(row["mjd"])
        fld = str(row["field"]).strip()
        u = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/{tel}/{fld}/{pl}/{mj}/{prefix_v}-dr17-{pl}-{mj}-{fib:03d}.fits"
        rv = requests.get(u, timeout=30)
        if not rv.ok:
            continue
        with fits.open(io.BytesIO(rv.content)) as hv:
            fv = hv[1].data[ci]
            if pv >= len(fv):
                continue
            bg = float(np.nanmedian(fv[max(0, pv - 30) : min(len(fv), pv + 31)]))
            pk = float(np.nanmax(fv[max(0, pv - 2) : min(len(fv), pv + 3)]))
            n_chk += 1
            if bg > 0 and (pk - bg) / bg >= 0.08:
                n_rep += 1
    return n_rep, n_chk


def main() -> None:
    adir = Path("outputs/apogee_deep")
    targets = pd.read_parquet(adir / "targets_deep.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()

    # --- MODE 1 (PERSISTENT MULTI-VISIT) ---
    sc = pd.read_csv(adir / "apogee_deep_static_candidates.csv")
    sc["apogee_id"] = sc["apogee_id"].astype(str).str.strip()
    sv = sc[sc["vet_pass"] == True].copy()
    sv["astro_line"] = sv["wave_rest_A"].apply(match_astro_line)
    sv["rest_bin"] = (sv["wave_rest_A"] / 1.5).round() * 1.5
    sv["topo_bin"] = (sv["wave_topo_med_A"] / 1.5).round() * 1.5
    sv = (
        sv.merge(sv.groupby("rest_bin")["apogee_id"].nunique().rename("rest_n"), on="rest_bin")
        .merge(sv.groupby("topo_bin")["apogee_id"].nunique().rename("topo_n"), on="topo_bin")
    )
    print(f"=== MODE 1 SUMMARY: {len(sc):,} raw triggers -> {len(sv):,} vet_pass ===", flush=True)
    astro_hits = sv[sv["astro_line"] != ""]
    print(f"  Astrophysical emission lines (Br11-20 / [Fe II] / Fe II): {len(astro_hits):,} hits across {astro_hits['apogee_id'].nunique():,} stars!", flush=True)
    if len(astro_hits):
        print("  Top astrophysical detections (built-in pipeline validation!):", flush=True)
        print(astro_hits.sort_values("z_static", ascending=False)[["sample_tag", "apogee_id", "wave_rest_A", "astro_line", "contrast_pct", "z_static", "rv_teff"]].head(8).to_string(index=False), flush=True)

    # Unidentified narrow persistent shortlist: no known astro line, unique rest-frame wavelength (rest_n<=2), LSF width 9-20 km/s, contrast>=8%
    m1_short = sv[
        (sv["astro_line"] == "")
        & (sv["rest_n"] <= 2)
        & (sv["topo_n"] <= 3)
        & (sv["fit_fwhm_kms"] >= 9.0)
        & (sv["fit_fwhm_kms"] <= 20.0)
        & (sv["contrast_pct"] >= 8.0)
        & (sv["above_p90_pct"] >= 5.0)
    ].sort_values("z_static", ascending=False)
    print(f"\n=== STAGE 2 AUDIT: MODE 1 UNIDENTIFIED SHORTLIST ({len(m1_short)} candidates, auditing top 20) ===", flush=True)
    m1_rows = []
    for _, cand in m1_short.head(20).iterrows():
        aid = str(cand["apogee_id"]).strip()
        w_rest = float(cand["wave_rest_A"])
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
        # Check whether star has MULTIPLE emission lines (e.g. redshifted galaxy / unusual Be star / symbiotic!)
        try:
            st = fetch_apstar(tel, fld, aid)
            v0 = st["visits"][0]
            w_topo = w_rest * (1.0 + (float(st["vhelio_avg"]) - float(v0["bc_kms"])) / C_KMS)
            res = check_apvisit_and_ap1d(tel, fld, str(v0["plate"]).strip(), int(v0["mjd"]), int(v0["fiber"]), w_topo)
            verdict = "NEEDS_DEEP_HUMAN_LOOK!"
            ctrl_rep, ctrl_chk = 0, 0
            if res["is_boxcar"]:
                verdict = "APFLAT_BOXCAR_DEFECT"
            elif res["is_sawtooth"]:
                verdict = "SINGLE_DITHER_SAWTOOTH"
            elif res["adj_bloom"]:
                verdict = "ADJACENT_FIBER_BLOOM"
            elif res["ap1d_tot"] >= 2 and res["ap1d_pos"] <= 1:
                verdict = "SINGLE_EXPOSURE_CR"
            elif res["ap1d_tot"] > 0 and res["ap1d_pos"] == 0:
                verdict = "NOT_IN_RAW_AP1D"
            elif int(cand["mask_or"]) & (1 << 11):
                verdict = "PERSIST_LOW_FLAG"
            else:
                # Run same-fiber control star test!
                ctrl_rep, ctrl_chk = check_same_fiber_controls(tel, int(v0["fiber"]), int(v0["mjd"]), str(v0["plate"]).strip(), res["chip"], res["pv"])
                if ctrl_rep >= 1:
                    verdict = f"SAME_FIBER_ARTIFACT({ctrl_rep}/{ctrl_chk})"
            print(
                f"  [{cand['sample_tag']:19s}] {aid} ({cand['hostname'] or '-'}) w={w_rest:8.2f}A Z={cand['z_static']:6.1f} "
                f"c={cand['contrast_pct']:+5.1f}% nfib={int(cand['n_unique_fibers'])} | "
                f"box={res['is_boxcar']} saw={res['is_sawtooth']} ap1D={res['ap1d_pos']}/{res['ap1d_tot']} "
                f"bloom={res['adj_bloom']} ctrl={ctrl_rep}/{ctrl_chk} -> {verdict}",
                flush=True,
            )
            m1_rows.append({**cand.to_dict(), **res, "ctrl_rep": ctrl_rep, "ctrl_chk": ctrl_chk, "verdict": verdict})
        except Exception as e:
            print(f"  {aid}: err {e}", flush=True)
    pd.DataFrame(m1_rows).to_csv(adir / "audit_deep_mode1.csv", index=False)

    # --- MODE 2 (DIFFERENTIAL VARIABLE / ORBITING / INTERMITTENT) ---
    dc = pd.read_csv(adir / "apogee_deep_diff_candidates.csv")
    dc["apogee_id"] = dc["apogee_id"].astype(str).str.strip()
    dv = dc[dc["vet_pass"] == True].copy()
    dv["astro_line"] = dv["wave_rest_A"].apply(match_astro_line)
    dv["topo_bin"] = (dv["wave_topo_A"] / 2.0).round() * 2.0
    dv["rest_bin"] = (dv["wave_rest_A"] / 2.0).round() * 2.0
    dv = (
        dv.merge(dv.groupby(["plate", "mjd", "topo_bin"])["apogee_id"].nunique().rename("pm"), on=["plate", "mjd", "topo_bin"])
        .merge(dv.groupby("topo_bin")["apogee_id"].nunique().rename("tn"), on="topo_bin")
        .merge(dv.groupby("rest_bin")["apogee_id"].nunique().rename("rn"), on="rest_bin")
    )
    print(f"\n=== MODE 2 SUMMARY: {len(dc):,} raw triggers -> {len(dv):,} vet_pass ===", flush=True)
    # Check multi-visit repeating differential stars first!
    rep_stars = dv[(dv["pm"] == 1) & (dv["astro_line"] == "") & (dv["sky_z"].abs() < 2.5)].groupby("apogee_id")["visit_idx"].nunique()
    rep_stars = rep_stars[rep_stars >= 2]
    print(f"  Multi-visit repeating Mode 2 stars (non-plate-mate, non-astro): {len(rep_stars)}", flush=True)
    if len(rep_stars):
        print(dv[dv["apogee_id"].isin(rep_stars.index)][["sample_tag", "hostname", "apogee_id", "visit_idx", "wave_rest_A", "wave_topo_A", "z_diff", "excess_above_bg_pct"]].head(15).to_string(index=False), flush=True)

    m2_short = dv[
        (dv["astro_line"] == "")
        & (dv["pm"] == 1)
        & (dv["tn"] <= 2)
        & (dv["rn"] <= 2)
        & (dv["fit_fwhm_kms"] >= 10.0)
        & (dv["fit_fwhm_kms"] <= 18.5)
        & (dv["fit_rchi2"] < 2.5)
        & (dv["nb_ratio"] >= 0.55)
        & (dv["nb_ratio"] <= 1.0)
        & (dv["sky_z"].abs() < 2.0)
        & (dv["excess_above_bg_pct"] >= 6.0)
    ].sort_values("z_diff", ascending=False)
    print(f"\n=== STAGE 2 AUDIT: MODE 2 ULTRA-CLEAN SHORTLIST ({len(m2_short)} candidates, auditing top 25) ===", flush=True)
    m2_rows = []
    for _, cand in m2_short.head(25).iterrows():
        aid = str(cand["apogee_id"]).strip()
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
        plate = str(cand["plate"]).replace(".0", "").strip()
        mjd = int(cand["mjd"])
        fib = int(cand["fiber"])
        w_topo = float(cand["wave_topo_A"])
        try:
            res = check_apvisit_and_ap1d(tel, fld, plate, mjd, fib, w_topo)
            verdict = "SURVIVES_ALL_CHECKS_NEEDS_DEEP_LOOK!"
            ctrl_rep, ctrl_chk = 0, 0
            if res["is_boxcar"]:
                verdict = "APFLAT_BOXCAR_DEFECT"
            elif res["is_sawtooth"]:
                verdict = "SINGLE_DITHER_SAWTOOTH"
            elif res["adj_bloom"]:
                verdict = "ADJACENT_FIBER_BLOOM"
            elif res["ap1d_tot"] >= 2 and res["ap1d_pos"] <= 1:
                verdict = "SINGLE_EXPOSURE_CR"
            elif res["ap1d_tot"] > 0 and res["ap1d_pos"] == 0:
                verdict = "NOT_IN_RAW_AP1D"
            elif int(cand["mask_or"]) & (1 << 11):
                verdict = "PERSIST_LOW_FLAG"
            else:
                ctrl_rep, ctrl_chk = check_same_fiber_controls(tel, fib, mjd, plate, res["chip"], res["pv"])
                if ctrl_rep >= 1:
                    verdict = f"SAME_FIBER_ARTIFACT({ctrl_rep}/{ctrl_chk})"
            print(
                f"  [{cand['sample_tag']:19s}] {aid} ({plate}-{mjd}-f{fib:03d}) w_topo={w_topo:8.2f}A Z={cand['z_diff']:5.1f} "
                f"exc={cand['excess_above_bg_pct']:+5.1f}% | box={res['is_boxcar']} saw={res['is_sawtooth']} "
                f"ap1D={res['ap1d_pos']}/{res['ap1d_tot']} bloom={res['adj_bloom']}({res['adj_ratio']}x) "
                f"ctrl={ctrl_rep}/{ctrl_chk} -> {verdict}",
                flush=True,
            )
            m2_rows.append({**cand.to_dict(), **res, "ctrl_rep": ctrl_rep, "ctrl_chk": ctrl_chk, "verdict": verdict})
        except Exception as e:
            print(f"  {aid} ({plate}-{mjd}-f{fib:03d}): err {e}", flush=True)
    pd.DataFrame(m2_rows).to_csv(adir / "audit_deep_mode2.csv", index=False)


if __name__ == "__main__":
    main()
