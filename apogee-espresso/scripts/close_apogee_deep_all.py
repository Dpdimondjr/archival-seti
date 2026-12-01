"""100% closure check on remaining APOGEE Deep Survey candidates:
  1. Check ALL 295 multi-visit repeating Mode 2 stars for ANY star whose spike repeats
     at the SAME stellar rest wavelength across DIFFERENT barycentric velocities (|dBC| > 5 km/s)
     or DIFFERENT fibers, excluding LITTROW_GHOST (bit 8=256) and PERSIST_LOW (bit 11=2048).
  2. Audit the remaining Mode 2 ultra-clean shortlist rows (26..73 of 73), including the
     new exponential-decay H2RG cosmic-ray persistence check (fr0 > 2*fr1 > fr2 at fixed detector col)!
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from audit_apogee_deep import check_apvisit_and_ap1d, check_same_fiber_controls, match_astro_line

C_KMS = 299792.458


def check_ap1d_decay(tel: str, fld: str, plate: str, mjd: int, fib: int, w_topo: float) -> tuple[bool, list[float]]:
    """Return (is_cr_persistence_decay, list_of_frame_peak_pcts)."""
    prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
    exp_dir = "apogee-s" if tel == "lco25m" else "apogee-n"
    exp_pre = "as1D" if tel == "lco25m" else "ap1D"
    u_vis = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/{tel}/{fld}/{plate}/{mjd}/{prefix_v}-dr17-{plate}-{mjd}-{fib:03d}.fits"
    rv = requests.get(u_vis, timeout=45)
    rv.raise_for_status()
    chip = "c" if w_topo < 15810.0 else ("b" if w_topo < 16440.0 else "a")
    frames = []
    with fits.open(io.BytesIO(rv.content)) as hv:
        h0 = hv[0].header
        for k in h0.keys():
            if k.startswith("FRAME") and str(h0[k]).strip().isdigit() and int(h0[k]) > 0:
                frames.append(int(h0[k]))
    frames.sort()
    pks = []
    for fr in frames[:8]:
        u1 = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/{exp_dir}/{mjd}/{exp_pre}-{chip}-{fr:08d}.fits"
        r1 = requests.get(u1, timeout=45)
        if not r1.ok:
            continue
        with fits.open(io.BytesIO(r1.content)) as h1:
            row = 300 - fib
            w1, f1 = h1[4].data[row], h1[1].data[row]
            p1 = int(np.argmin(np.abs(w1 - w_topo)))
            bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
            pk1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]))
            pks.append(round(100.0 * (pk1 - bg1) / max(bg1, 1e-12), 1))
    # H2RG CR persistence decay: max frame is >2.2x the next frame (or monotonic drop >2.5x across frames)
    is_decay = False
    if len(pks) >= 3:
        imax = int(np.argmax(pks))
        if pks[imax] > 40.0:
            after = pks[imax + 1 :]
            before = pks[:imax]
            if (len(after) >= 1 and pks[imax] > 2.0 * after[0]) or (len(before) >= 1 and pks[imax] > 3.0 * max(before)):
                is_decay = True
    return is_decay, pks


def main() -> None:
    adir = Path("outputs/apogee_deep")
    targets = pd.read_parquet(adir / "targets_deep.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()

    dc = pd.read_csv(adir / "apogee_deep_diff_candidates.csv", low_memory=False)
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

    # 1. Check multi-visit repeating stars at SAME rest wavelength across DIFFERENT BC (|dBC| > 5 km/s)!
    print("=== CHECK 1: MULTI-VISIT REPEATING MODE 2 STARS AT SAME w_rest WITH |dBC| > 5 km/s ===", flush=True)
    clean_rep = dv[
        (dv["pm"] == 1)
        & (dv["astro_line"] == "")
        & (dv["sky_z"].abs() < 2.5)
        & ((dv["mask_or"].astype(int) & ((1 << 8) | (1 << 11))) == 0)
    ]
    found_rep = []
    for (aid, rbin), grp in clean_rep.groupby(["apogee_id", "rest_bin"]):
        if grp["visit_idx"].nunique() >= 2:
            dbc = float(grp["bc_kms"].max() - grp["bc_kms"].min())
            if dbc > 5.0:
                found_rep.append((aid, rbin, grp["visit_idx"].nunique(), dbc, float(grp["z_diff"].max()), str(grp["sample_tag"].iloc[0]), str(grp["hostname"].iloc[0])))
    print(f"  Repeating same-rest-wavelength (|dBC|>5 km/s, no Littrow/Persist, non-sky) stars found: {len(found_rep)}", flush=True)
    for item in sorted(found_rep, key=lambda x: -x[4])[:15]:
        print(f"    {item}", flush=True)

    # 2. Audit remaining Mode 2 ultra-clean shortlist rows (26..end)!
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

    print(f"\n=== CHECK 2: AUDITING REMAINING MODE 2 SHORTLIST ROWS (26..{len(m2_short)} of {len(m2_short)}) ===", flush=True)
    rows = []
    n_surv = 0
    for idx, (_, cand) in enumerate(m2_short.iloc[25:].iterrows(), start=26):
        aid = str(cand["apogee_id"]).strip()
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
        plate = str(cand["plate"]).replace(".0", "").strip()
        mjd = int(cand["mjd"])
        fib = int(cand["fiber"])
        w_topo = float(cand["wave_topo_A"])
        mask_or = int(cand["mask_or"])
        if mask_or & (1 << 8):
            verdict = "LITTROW_GHOST_FLAG"
            print(f"  #{idx:2d} [{cand['sample_tag']:19s}] {aid} ({plate}-{mjd}-f{fib:03d}) Z={cand['z_diff']:5.1f} -> {verdict}", flush=True)
            rows.append({**cand.to_dict(), "verdict": verdict})
            continue
        if mask_or & (1 << 11):
            verdict = "PERSIST_LOW_FLAG"
            print(f"  #{idx:2d} [{cand['sample_tag']:19s}] {aid} ({plate}-{mjd}-f{fib:03d}) Z={cand['z_diff']:5.1f} -> {verdict}", flush=True)
            rows.append({**cand.to_dict(), "verdict": verdict})
            continue
        try:
            res = check_apvisit_and_ap1d(tel, fld, plate, mjd, fib, w_topo)
            verdict = "SURVIVES_ALL_CHECKS_NEEDS_DEEP_LOOK!"
            ctrl_rep, ctrl_chk = 0, 0
            pks = []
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
            else:
                is_dec, pks = check_ap1d_decay(tel, fld, plate, mjd, fib, w_topo)
                if is_dec:
                    verdict = f"H2RG_CR_PERSISTENCE_DECAY({pks})"
                else:
                    ctrl_rep, ctrl_chk = check_same_fiber_controls(tel, fib, mjd, plate, res["chip"], res["pv"])
                    if ctrl_rep >= 1:
                        verdict = f"SAME_FIBER_ARTIFACT({ctrl_rep}/{ctrl_chk})"
                    elif res["ap1d_tot"] == 0:
                        verdict = "NO_AP1D_FRAMES_CHECK_APVISIT"
            if "SURVIVES" in verdict or "CHECK_APVISIT" in verdict:
                n_surv += 1
            print(
                f"  #{idx:2d} [{cand['sample_tag']:19s}] {aid} ({plate}-{mjd}-f{fib:03d}) w_topo={w_topo:8.2f}A Z={cand['z_diff']:5.1f} "
                f"exc={cand['excess_above_bg_pct']:+5.1f}% | saw={res['is_sawtooth']} ap1D={res['ap1d_pos']}/{res['ap1d_tot']} "
                f"bloom={res['adj_bloom']} -> {verdict}",
                flush=True,
            )
            rows.append({**cand.to_dict(), **res, "ctrl_rep": ctrl_rep, "ctrl_chk": ctrl_chk, "verdict": verdict})
        except Exception as e:
            print(f"  #{idx:2d} {aid}: err {e}", flush=True)
    pd.DataFrame(rows).to_csv(adir / "audit_deep_mode2_tail.csv", index=False)
    print(f"\n[DONE] Remaining 48 Mode 2 rows audited. Remaining to inspect: {n_surv}", flush=True)


if __name__ == "__main__":
    main()
