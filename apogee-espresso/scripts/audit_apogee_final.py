"""Stage 2 decisive forensic audit of the top APOGEE DR17 near-IR Mode 1 and Mode 2 survivors.

Checks:
  - Mode 1 (persistent): true peak-to-continuum contrast (separating gentle 2% continuum bumps
    from genuine narrow emission spikes) + telluric/bad-pixel/sky hygiene.
  - Mode 2 (isolated single-visit): verifies true positive excess vs other visits (not telluric dip
    in comparison visits), checks native apVisit, checks persistence across all 500s dithered ap1D
    exposures (ruling out 1-frame CRs), and checks adjacent fibers (fiber +- 1) in ap1D (ruling out
    H2RG bright-neighbor saturation bloom!).
"""

from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from lasertomo.apogee import SDSS_APOGEE_SAS, fetch_apstar

C_KMS = 299792.458


def _chip_letter(wave_A: float) -> str:
    if wave_A < 15810.0:
        return "c"
    if wave_A < 16440.0:
        return "b"
    return "a"


def audit_mode1(df_m1: pd.DataFrame, targets: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    print("=== STAGE 2 AUDIT: TOP 12 UNIQUE MODE 1 (PERSISTENT MULTI-VISIT) CANDIDATES ===", flush=True)
    rows = []
    for _, cand in df_m1.head(12).iterrows():
        aid = str(cand["apogee_id"]).strip()
        w0 = float(cand["w_rest_true"])
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        try:
            st = fetch_apstar(trow["telescope"], trow["field"], aid)
        except Exception as e:
            print(f"  {aid}: fetch err {e}", flush=True)
            continue
        p0 = int(np.searchsorted(st["wave"], w0))
        vf = st["v_flux"]
        med = np.nanmedian(vf, axis=0)
        bg = float(np.nanmedian(med[max(0, p0 - 30) : min(len(med), p0 + 31)]))
        p90 = float(np.nanpercentile(med[max(0, p0 - 40) : min(len(med), p0 + 41)], 90))
        peak = float(med[p0])
        contrast_pct = 100.0 * (peak - bg) / max(bg, 1e-12)
        above_p90_pct = 100.0 * (peak - p90) / max(p90, 1e-12)
        # Check if core has APOGEE_PIXMASK persistence bit 11 (2048 = PERSIST_LOW!)
        mask_or = int(np.bitwise_or.reduce(st["v_mask"][:, p0]))
        has_persist_low = bool(mask_or & (1 << 11))
        # Check neighbor pixels +-2 px vs peak (true spike has steep drop on both sides)
        wings = float(0.5 * (med[p0 - 3] + med[p0 + 3]))
        sharp_pct = 100.0 * (peak - wings) / max(wings, 1e-12)

        verdict = "NEEDS_FOLLOWUP"
        if contrast_pct < 8.0 or above_p90_pct < 5.0 or sharp_pct < 5.0:
            verdict = "LOW_CONTRAST_CONTINUUM_BUMP"
        elif has_persist_low:
            verdict = "PERSISTENCE_LOW_FLAG"

        print(
            f"  {aid} d={cand['dist_pc']:5.1f}pc Teff={cand['rv_teff']:4.0f}K w={w0:8.2f}A "
            f"Z={cand['z_static']:6.1f} | contrast={contrast_pct:+5.1f}% aboveP90={above_p90_pct:+5.1f}% "
            f"sharp={sharp_pct:+5.1f}% maskOR={mask_or} -> {verdict}",
            flush=True,
        )
        rows.append(
            {
                "apogee_id": aid,
                "dist_pc": float(cand["dist_pc"]),
                "rv_teff": float(cand["rv_teff"]),
                "w_rest_A": w0,
                "z_static": float(cand["z_static"]),
                "contrast_pct": contrast_pct,
                "above_p90_pct": above_p90_pct,
                "sharp_pct": sharp_pct,
                "mask_or": mask_or,
                "verdict": verdict,
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "audit_mode1_persistent.csv", index=False)
    return df_out


def audit_mode2(df_m2: pd.DataFrame, targets: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    print("\n=== STAGE 2 AUDIT: TOP 12 ULTRA-CLEAN MODE 2 (DIFFERENTIAL) CANDIDATES (WITH ap1D DITHER & FIBER+-1 BLOOM CHECK) ===", flush=True)
    rows = []
    for _, cand in df_m2.head(12).iterrows():
        aid = str(cand["apogee_id"]).strip()
        w_rest = float(cand["w_rest_true"])
        w_topo = float(cand["w_topo_true"])
        vi = int(cand["visit_idx"])
        plate = str(cand["plate"]).replace(".0", "").strip()
        mjd = int(cand["mjd"])
        fib = int(cand["fiber"])
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        tel = str(trow["telescope"]).strip()
        fld = str(trow["field"]).strip()

        try:
            st = fetch_apstar(tel, fld, aid)
        except Exception as e:
            print(f"  {aid}: fetch apStar err {e}", flush=True)
            continue

        p0 = int(np.searchsorted(st["wave"], w_rest))
        vf = st["v_flux"]
        other_idx = [i for i in range(vf.shape[0]) if i != vi]
        other_med = np.nanmedian(vf[other_idx], axis=0)
        bg_this = float(np.nanmedian(vf[vi, max(0, p0 - 30) : min(vf.shape[1], p0 + 31)]))
        bg_oth = float(np.nanmedian(other_med[max(0, p0 - 30) : min(vf.shape[1], p0 + 31)]))
        sc = (bg_this / bg_oth) if bg_oth > 0 else 1.0
        peak_this = float(vf[vi, p0])
        peak_oth = float(other_med[p0] * sc)
        # Check if "spike" is actually a telluric/absorption dip in comparison visits (peak_this <= bg_this * 1.04)
        excess_above_bg_pct = 100.0 * (peak_this - bg_this) / max(bg_this, 1e-12)
        excess_above_oth_pct = 100.0 * (peak_this - peak_oth) / max(bg_this, 1e-12)
        oth_dip_pct = 100.0 * (peak_oth - bg_this) / max(bg_this, 1e-12)

        verdict = "NEEDS_AP1D"
        n_frames_tot = 0
        n_frames_pos = 0
        adj_bloom = False
        adj_bright_ratio = 0.0

        if excess_above_bg_pct < 5.0 and oth_dip_pct < -5.0:
            verdict = "TELLURIC_DIP_IN_OTHER_VISITS"
        elif excess_above_bg_pct < 5.0:
            verdict = "LOW_CONTRAST_NOISE"
        else:
            # Fetch apVisit + ap1D exposures for decisive dither & fiber+-1 bloom check!
            prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
            exp_dir = "apogee-s" if tel == "lco25m" else "apogee-n"
            exp_pre = "as1D" if tel == "lco25m" else "ap1D"
            u_vis = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/{tel}/{fld}/{plate}/{mjd}/{prefix_v}-dr17-{plate}-{mjd}-{fib:03d}.fits"
            try:
                rv = requests.get(u_vis, timeout=45)
                rv.raise_for_status()
                frames = []
                with fits.open(io.BytesIO(rv.content)) as hv:
                    h0 = hv[0].header
                    for k in h0.keys():
                        if k.startswith("FRAME") and str(h0[k]).strip().isdigit():
                            frames.append(int(h0[k]))
                chip = _chip_letter(w_topo)
                n_frames_tot = len(frames)
                frame_snrs = []
                for fr in frames[:8]:
                    u1d = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/{exp_dir}/{mjd}/{exp_pre}-{chip}-{fr:08d}.fits"
                    r1 = requests.get(u1d, timeout=45)
                    if not r1.ok:
                        continue
                    with fits.open(io.BytesIO(r1.content)) as h1:
                        row_t = 300 - fib
                        w1 = h1[4].data[row_t]
                        f1 = h1[1].data[row_t]
                        e1 = h1[2].data[row_t]
                        p1 = int(np.argmin(np.abs(w1 - w_topo)))
                        bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
                        mad1 = float(1.4826 * np.nanmedian(np.abs(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)] - bg1)))
                        sig1 = max(mad1, float(e1[p1]) if np.isfinite(e1[p1]) and e1[p1] > 0 else 1.0, 1.0)
                        peak1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]) - bg1)
                        snr1 = peak1 / sig1
                        frame_snrs.append(snr1)
                        if snr1 >= 3.5:
                            n_frames_pos += 1
                        # Check adjacent fibers (fib - 1, fib + 1) at the EXACT SAME detector column p1!
                        for adj_f in (fib - 1, fib + 1):
                            if 1 <= adj_f <= 300:
                                row_a = 300 - adj_f
                                fa = h1[1].data[row_a]
                                ma = h1[3].data[row_a]
                                bg_a = float(np.nanmedian(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)]))
                                if bg1 > 0 and bg_a / bg1 > adj_bright_ratio:
                                    adj_bright_ratio = bg_a / bg1
                                seg_a = fa[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                                mseg_a = ma[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                                # Saturation/bad-column drop-to-zero OR bright spike in adjacent fiber!
                                if (bg_a > 5.0 * max(bg1, 1.0) and (np.any(seg_a <= 0.1 * bg_a) or np.any(mseg_a & 7))) or (
                                    np.nanmax(seg_a - bg_a) > 6.0 * max(1.4826 * np.nanmedian(np.abs(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)] - bg_a)), 1.0)
                                ):
                                    adj_bloom = True

                if adj_bloom:
                    verdict = "ADJACENT_FIBER_BLOOM_OR_SKY"
                elif n_frames_tot >= 2 and n_frames_pos <= 1:
                    verdict = "SINGLE_DITHER_COSMIC_RAY"
                elif n_frames_pos == 0:
                    verdict = "NOT_IN_RAW_AP1D"
                else:
                    verdict = "SURVIVES_AP1D_NEEDS_DEEP_LOOK!"
            except Exception as e:
                verdict = f"AP1D_ERR:{str(e)[:40]}"

        print(
            f"  {aid} ({plate}-{mjd}-f{fib:03d}) w_topo={w_topo:8.2f}A Z={cand['z_diff']:5.1f} | "
            f"exc_bg={excess_above_bg_pct:+5.1f}% oth_dip={oth_dip_pct:+5.1f}% | "
            f"ap1D={n_frames_pos}/{n_frames_tot} adj_bloom={adj_bloom} adjR={adj_bright_ratio:4.1f}x -> {verdict}",
            flush=True,
        )
        rows.append(
            {
                "apogee_id": aid,
                "dist_pc": float(cand["dist_pc"]),
                "plate": plate,
                "mjd": mjd,
                "fiber": fib,
                "w_rest_A": w_rest,
                "w_topo_A": w_topo,
                "z_diff": float(cand["z_diff"]),
                "excess_above_bg_pct": excess_above_bg_pct,
                "oth_dip_pct": oth_dip_pct,
                "ap1d_frames_pos": n_frames_pos,
                "ap1d_frames_tot": n_frames_tot,
                "adj_bloom": adj_bloom,
                "adj_bright_ratio": adj_bright_ratio,
                "verdict": verdict,
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "audit_mode2_differential.csv", index=False)
    return df_out


def main() -> None:
    adir = Path("outputs/apogee")
    targets = pd.read_parquet(adir / "targets.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()

    # Reconstruct Stage 1 Mode 1 & Mode 2 shortlists
    sc = pd.read_csv(adir / "apogee_static_candidates.csv")
    sc["apogee_id"] = sc["apogee_id"].astype(str).str.strip()
    sv = sc[sc["vet_pass"] == True].merge(targets[["apogee_id", "vhelio_avg"]], on="apogee_id", how="left")
    sv["w_rest_true"] = sv["wave_bary_A"]
    sv["rest_bin"] = (sv["w_rest_true"] / 1.5).round() * 1.5
    sv = sv.merge(sv.groupby("rest_bin")["apogee_id"].nunique().rename("rest_n"), on="rest_bin")
    df_m1 = sv[(sv["rest_n"] == 1) & (sv["fit_fwhm_kms"] >= 9.0) & (sv["fit_fwhm_kms"] <= 20.0)].sort_values("z_static", ascending=False)

    dc = pd.read_csv(adir / "apogee_diff_candidates.csv")
    dc["apogee_id"] = dc["apogee_id"].astype(str).str.strip()
    dv = dc[dc["vet_pass"] == True].merge(targets[["apogee_id", "vhelio_avg"]], on="apogee_id", how="left")
    dv["w_rest_true"] = dv["wave_bary_A"]
    dv["w_topo_true"] = dv["w_rest_true"] * (1.0 + (dv["vhelio_avg"].fillna(0.0) - dv["bc_kms"].fillna(0.0)) / C_KMS)
    dv["topo_bin"] = (dv["w_topo_true"] / 2.0).round() * 2.0
    dv["rest_bin"] = (dv["w_rest_true"] / 2.0).round() * 2.0
    dv = (
        dv.merge(dv.groupby(["plate", "mjd", "topo_bin"])["apogee_id"].nunique().rename("pm"), on=["plate", "mjd", "topo_bin"])
        .merge(dv.groupby("topo_bin")["apogee_id"].nunique().rename("tn"), on="topo_bin")
        .merge(dv.groupby("rest_bin")["apogee_id"].nunique().rename("rn"), on="rest_bin")
    )
    df_m2 = dv[
        (dv["pm"] == 1)
        & (dv["tn"] <= 2)
        & (dv["rn"] <= 2)
        & (dv["fit_fwhm_kms"] >= 10.5)
        & (dv["fit_fwhm_kms"] <= 18.0)
        & (dv["fit_rchi2"] < 2.0)
        & (dv["nb_ratio"] >= 0.58)
        & (dv["nb_ratio"] <= 0.98)
        & (dv["sky_z"].abs() < 2.0)
    ].sort_values("z_diff", ascending=False)

    audit_mode1(df_m1, targets, adir)
    audit_mode2(df_m2, targets, adir)


if __name__ == "__main__":
    main()
