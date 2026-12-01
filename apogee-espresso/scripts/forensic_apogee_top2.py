"""Deep forensic inspection of APOGEE DR17 Mode 1 survivor 2M12462880+2620402,
Mode 2 top spike 2M14271910+5802422, and the remaining rows (13+) of both shortlists.
"""

from __future__ import annotations

import io
import json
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


def _chip_letter(wave_A: float) -> str:
    if wave_A < 15810.0:
        return "c"
    if wave_A < 16440.0:
        return "b"
    return "a"


def query_sdss_star(apogee_id: str) -> dict:
    out = {}
    for tbl in ("apogeeStar", "aspcapStar"):
        sql = f"SELECT TOP 1 * FROM {tbl} WHERE apogee_id = '{apogee_id}'"
        try:
            r = requests.get(SDSS_SQL, params={"cmd": sql, "format": "json"}, timeout=45)
            r.raise_for_status()
            data = r.json()
            if data and data[0].get("Rows"):
                row = data[0]["Rows"][0]
                keep = [
                    "apogee_id", "telescope", "field", "ra", "dec", "snr", "nvisits",
                    "vhelio_avg", "vscatter", "verr", "starflag", "starflags", "andflag", "andflags",
                    "rv_teff", "rv_logg", "rv_feh", "j", "h", "k", "teff", "logg", "m_h", "vsini",
                    "aspcapflag", "aspcapflags", "gaiaedr3_source_id", "gaiaedr3_parallax",
                    "gaiaedr3_phot_g_mean_mag", "gaiaedr3_r_med_geo", "apogee2_target1", "apogee2_target2",
                ]
                out[tbl] = {k: row[k] for k in row if k.lower() in keep}
        except Exception as e:
            out[tbl] = {"err": str(e)}
    return out


def query_simbad(ra: float, dec: float) -> list[dict]:
    adql = f"""
    SELECT TOP 10 main_id, otype, otype_txt, sp_type, ra, dec,
           DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep_arcsec
    FROM basic
    WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.008333))
    ORDER BY sep_arcsec ASC
    """
    r = requests.post(
        "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
        data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
        timeout=30,
    )
    if not r.ok:
        return []
    j = r.json()
    cols = [m["name"] for m in j.get("metadata", [])]
    return [dict(zip(cols, row)) for row in j.get("data", [])]


def inspect_visit_ap1d(tel: str, fld: str, plate: str, mjd: int, fib: int, w_topo: float) -> dict:
    prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
    exp_dir = "apogee-s" if tel == "lco25m" else "apogee-n"
    exp_pre = "as1D" if tel == "lco25m" else "ap1D"
    u_vis = (
        f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/"
        f"{tel}/{fld}/{plate}/{mjd}/{prefix_v}-dr17-{plate}-{mjd}-{fib:03d}.fits"
    )
    rv = requests.get(u_vis, timeout=45)
    rv.raise_for_status()

    out = {"url_visit": u_vis, "frames": []}
    with fits.open(io.BytesIO(rv.content)) as hv:
        h0 = hv[0].header
        out["vis_bc"] = float(h0.get("BC", np.nan))
        out["vis_vhelio"] = float(h0.get("VHELIO", np.nan))
        out["vis_snr"] = float(h0.get("SNR", np.nan))
        out["vis_starflag"] = int(h0.get("STARFLAG", 0))
        out["vis_dither"] = str(h0.get("DITHPIX", ""))
        out["vis_nframes"] = int(h0.get("NFRAMES", 0))

        # Check native apVisit spectrum at w_topo!
        # HDU 1=flux, 2=err, 3=mask, 4=wave, 5=sky, 6=skyerr, 7=telluric (chips: 0=red a, 1=green b, 2=blue c)
        chip_map = {"a": 0, "b": 1, "c": 2}
        chip = _chip_letter(w_topo)
        ci = chip_map[chip]
        wv = hv[4].data[ci]
        fv = hv[1].data[ci]
        ev = hv[2].data[ci]
        mv = hv[3].data[ci]
        skyv = hv[5].data[ci]
        telv = hv[7].data[ci]
        pv = int(np.argmin(np.abs(wv - w_topo)))
        bgv = float(np.nanmedian(fv[max(0, pv - 25) : min(len(fv), pv + 26)]))
        out["apVisit_chip"] = chip
        out["apVisit_px"] = pv
        out["apVisit_wave_A"] = float(wv[pv])
        out["apVisit_flux_window"] = [round(float(x), 2) for x in fv[max(0, pv - 4) : min(len(fv), pv + 5)]]
        out["apVisit_mask_window"] = [int(x) for x in mv[max(0, pv - 4) : min(len(mv), pv + 5)]]
        out["apVisit_sky_window"] = [round(float(x), 2) for x in skyv[max(0, pv - 4) : min(len(skyv), pv + 5)]]
        out["apVisit_tel_window"] = [round(float(x), 3) for x in telv[max(0, pv - 4) : min(len(telv), pv + 5)]]
        out["apVisit_bg"] = round(bgv, 2)
        out["apVisit_peak_pct"] = round(100.0 * (float(np.nanmax(fv[max(0, pv - 2) : min(len(fv), pv + 3)])) - bgv) / max(bgv, 1e-12), 1)

        frames = []
        for k in h0.keys():
            if k.startswith("FRAME") and str(h0[k]).strip().isdigit():
                frames.append((k, int(h0[k])))
        frames.sort(key=lambda x: x[1])

    for fk, fr in frames:
        u1d = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/{exp_dir}/{mjd}/{exp_pre}-{chip}-{fr:08d}.fits"
        r1 = requests.get(u1d, timeout=45)
        if not r1.ok:
            out["frames"].append({"frame": fr, "err": f"HTTP {r1.status_code}"})
            continue
        with fits.open(io.BytesIO(r1.content)) as h1:
            dith = float(h1[0].header.get("DITHPIX", np.nan))
            row_t = 300 - fib
            w1 = h1[4].data[row_t]
            f1 = h1[1].data[row_t]
            e1 = h1[2].data[row_t]
            m1 = h1[3].data[row_t]
            p1 = int(np.argmin(np.abs(w1 - w_topo)))
            bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
            mad1 = float(1.4826 * np.nanmedian(np.abs(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)] - bg1)))
            sig1 = max(mad1, float(e1[p1]) if np.isfinite(e1[p1]) and e1[p1] > 0 else 1.0, 1.0)
            pk1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]))
            snr1 = (pk1 - bg1) / sig1

            adj_info = {}
            for df in (-2, -1, 1, 2):
                af = fib + df
                if 1 <= af <= 300:
                    ra = 300 - af
                    fa = h1[1].data[ra]
                    ma = h1[3].data[ra]
                    bga = float(np.nanmedian(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)]))
                    sega = fa[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                    msega = ma[max(0, p1 - 2) : min(len(fa), p1 + 3)]
                    adj_info[f"f{af:03d}({df:+d})"] = {
                        "ratio": round(bga / max(bg1, 1e-12), 2),
                        "min_frac": round(float(np.nanmin(sega)) / max(bga, 1e-12), 2) if bga > 0 else 0.0,
                        "max_frac": round(float(np.nanmax(sega)) / max(bga, 1e-12), 2) if bga > 0 else 0.0,
                        "mask_or": int(np.bitwise_or.reduce(msega)),
                    }
            out["frames"].append(
                {
                    "frame": fr,
                    "dithpix": dith,
                    "col_p1": p1,
                    "wave_p1": round(float(w1[p1]), 3),
                    "bg1": round(bg1, 1),
                    "peak_pct": round(100.0 * (pk1 - bg1) / max(bg1, 1e-12), 1),
                    "snr1": round(snr1, 2),
                    "flux_win": [round(float(x), 1) for x in f1[max(0, p1 - 3) : min(len(f1), p1 + 4)]],
                    "mask_win": [int(x) for x in m1[max(0, p1 - 3) : min(len(f1), p1 + 4)]],
                    "adj": adj_info,
                }
            )
    return out


def deep_inspect_mode1_star(aid: str, w_rest: float, targets: pd.DataFrame) -> None:
    print(f"\n{'='*80}\nDEEP FORENSIC INSPECTION: MODE 1 STAR {aid} @ w_rest={w_rest:.3f} A\n{'='*80}", flush=True)
    trow = targets[targets["apogee_id"] == aid].iloc[0]
    tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
    meta = query_sdss_star(aid)
    print("SDSS apogeeStar/aspcapStar metadata:", json.dumps(meta, indent=2), flush=True)
    sim = query_simbad(float(trow["ra"]), float(trow["dec"]))
    print(f"SIMBAD within 30 arcsec ({len(sim)} matches):", json.dumps(sim[:5], indent=2), flush=True)

    st = fetch_apstar(tel, fld, aid)
    wave = st["wave"]
    p0 = int(np.searchsorted(wave, w_rest))
    vhelio_avg = float(meta.get("apogeeStar", {}).get("vhelio_avg", trow.get("vhelio_avg", 0.0)))
    print(f"\napStar visits ({len(st['visits'])}): vhelio_avg={vhelio_avg:.3f} km/s, p0={p0}, wave[p0]={wave[p0]:.3f} A", flush=True)

    # Check if there are OTHER strong emission spikes in this star's combined spectrum!
    med = np.nanmedian(st["v_flux"], axis=0)
    from scipy.ndimage import median_filter
    cont = median_filter(med, size=61)
    rel = (med - cont) / np.maximum(cont, 1e-12)
    bad = np.bitwise_or.reduce(st["v_mask"], axis=0) & ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 9) | (1 << 10) | (1 << 12))
    rel_clean = np.where((bad == 0) & (cont > 0), rel, -99.0)
    top_idx = np.argsort(rel_clean)[::-1]
    peaks = []
    for idx in top_idx:
        if rel_clean[idx] < 0.12 or len(peaks) >= 15:
            break
        if all(abs(idx - q) > 12 for q in peaks):
            peaks.append(int(idx))
    print(f"\nAll >12% emission spikes across entire 1.51-1.70 um spectrum ({len(peaks)} found):")
    for idx in peaks:
        print(f"  w_rest={wave[idx]:8.3f} A | rel={100*rel_clean[idx]:+6.1f}% | flux={med[idx]:8.1f} | cont={cont[idx]:8.1f} | maskOR={int(np.bitwise_or.reduce(st['v_mask'][:, idx]))}")

    # Per-visit detail around w_rest!
    print("\nPer-visit breakdown around w_rest:")
    for i, vm in enumerate(st["visits"]):
        vf = st["v_flux"][i]
        vmask = st["v_mask"][i]
        seg = vf[p0 - 8 : p0 + 9]
        wseg = wave[p0 - 8 : p0 + 9]
        bg = float(np.nanmedian(vf[p0 - 30 : p0 + 31]))
        pk_local = int(np.nanargmax(seg))
        w_pk_rest = float(wseg[pk_local])
        bc = float(vm["bc_kms"])
        w_pk_topo = w_pk_rest * (1.0 + (vhelio_avg - bc) / C_KMS)
        print(
            f"  Visit {i}: plate={vm['plate']} mjd={vm['mjd']} fib={vm['fiber']:3d} "
            f"BC={bc:+7.2f} km/s SNR={vm['snr']:5.1f} | "
            f"w_pk_rest={w_pk_rest:9.3f} A -> w_pk_topo={w_pk_topo:9.3f} A | "
            f"peak/bg={100*(seg[pk_local]-bg)/max(bg,1e-12):+6.1f}% | maskOR={int(np.bitwise_or.reduce(vmask[p0-2:p0+3]))}",
            flush=True,
        )
        print(f"    apStar flux[-4..+4]: {[round(float(x), 1) for x in vf[p0-4:p0+5]]}")
        print(f"    apStar mask[-4..+4]: {[int(x) for x in vmask[p0-4:p0+5]]}")

        # Fetch apVisit + ap1D for EVERY visit!
        try:
            res = inspect_visit_ap1d(tel, fld, str(vm["plate"]).strip(), int(vm["mjd"]), int(vm["fiber"]), w_pk_topo)
            print(
                f"    apVisit ({res['apVisit_chip']} px={res['apVisit_px']} w={res['apVisit_wave_A']:.3f}A): "
                f"peak={res['apVisit_peak_pct']:+.1f}% bg={res['apVisit_bg']} mask={res['apVisit_mask_window']}"
            )
            print(f"      flux={res['apVisit_flux_window']}")
            print(f"      sky ={res['apVisit_sky_window']}")
            print(f"      tell={res['apVisit_tel_window']}")
            for fr in res["frames"]:
                if "err" in fr:
                    print(f"      ap1D {fr['frame']}: {fr['err']}")
                else:
                    print(
                        f"      ap1D {fr['frame']} (dith={fr['dithpix']} col={fr['col_p1']} w={fr['wave_p1']}): "
                        f"peak={fr['peak_pct']:+.1f}% SNR={fr['snr1']:.1f} bg={fr['bg1']} mask={fr['mask_win']} "
                        f"adj={ {k: (v['ratio'], v['min_frac'], v['max_frac'], v['mask_or']) for k, v in fr['adj'].items()} }"
                    )
        except Exception as e:
            print(f"    apVisit/ap1D error: {e}", flush=True)


def deep_inspect_mode2_star(aid: str, plate: str, mjd: int, fib: int, w_rest: float, w_topo: float, targets: pd.DataFrame) -> None:
    print(f"\n{'='*80}\nDEEP FORENSIC INSPECTION: MODE 2 STAR {aid} ({plate}-{mjd}-f{fib:03d}) @ w_topo={w_topo:.3f} A\n{'='*80}", flush=True)
    trow = targets[targets["apogee_id"] == aid].iloc[0]
    tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
    st = fetch_apstar(tel, fld, aid)
    wave = st["wave"]
    p0 = int(np.searchsorted(wave, w_rest))
    for i, vm in enumerate(st["visits"]):
        vf = st["v_flux"][i]
        vmask = st["v_mask"][i]
        bg = float(np.nanmedian(vf[p0 - 30 : p0 + 31]))
        print(
            f"  Visit {i}: {vm['plate']}-{vm['mjd']}-f{vm['fiber']:03d} BC={vm['bc_kms']:+6.2f} "
            f"flux[-3..+3]={[round(float(x), 1) for x in vf[p0-3:p0+4]]} bg={bg:.1f} "
            f"mask[-3..+3]={[int(x) for x in vmask[p0-3:p0+4]]}"
        )
    res = inspect_visit_ap1d(tel, fld, plate, mjd, fib, w_topo)
    print(json.dumps(res, indent=2), flush=True)


def audit_remaining_shortlist(targets: pd.DataFrame) -> None:
    adir = Path("outputs/apogee")
    sc = pd.read_csv(adir / "apogee_static_candidates.csv")
    sc["apogee_id"] = sc["apogee_id"].astype(str).str.strip()
    sv = sc[sc["vet_pass"] == True].merge(targets[["apogee_id", "vhelio_avg"]], on="apogee_id", how="left")
    sv["w_rest_true"] = sv["wave_bary_A"]
    sv["rest_bin"] = (sv["w_rest_true"] / 1.5).round() * 1.5
    sv = sv.merge(sv.groupby("rest_bin")["apogee_id"].nunique().rename("rest_n"), on="rest_bin")
    df_m1 = sv[(sv["rest_n"] == 1) & (sv["fit_fwhm_kms"] >= 9.0) & (sv["fit_fwhm_kms"] <= 20.0)].sort_values("z_static", ascending=False)

    print(f"\n{'='*80}\nAUDITING REMAINING MODE 1 SHORTLIST ROWS (13..{len(df_m1)} of {len(df_m1)})\n{'='*80}", flush=True)
    for idx, (_, cand) in enumerate(df_m1.iloc[12:].iterrows(), start=13):
        aid = str(cand["apogee_id"]).strip()
        w0 = float(cand["w_rest_true"])
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        st = fetch_apstar(trow["telescope"], trow["field"], aid)
        p0 = int(np.searchsorted(st["wave"], w0))
        med = np.nanmedian(st["v_flux"], axis=0)
        bg = float(np.nanmedian(med[max(0, p0 - 30) : min(len(med), p0 + 31)]))
        p90 = float(np.nanpercentile(med[max(0, p0 - 40) : min(len(med), p0 + 41)], 90))
        peak = float(med[p0])
        wings = float(0.5 * (med[p0 - 3] + med[p0 + 3]))
        c_pct = 100.0 * (peak - bg) / max(bg, 1e-12)
        p90_pct = 100.0 * (peak - p90) / max(p90, 1e-12)
        sh_pct = 100.0 * (peak - wings) / max(wings, 1e-12)
        mask_or = int(np.bitwise_or.reduce(st["v_mask"][:, p0]))
        verdict = "NEEDS_FOLLOWUP"
        if c_pct < 8.0 or p90_pct < 5.0 or sh_pct < 5.0:
            verdict = "LOW_CONTRAST_CONTINUUM_BUMP"
        elif bool(mask_or & (1 << 11)):
            verdict = "PERSISTENCE_LOW_FLAG"
        print(f"  #{idx:2d} {aid} d={cand['dist_pc']:5.1f}pc Teff={cand['rv_teff']:4.0f}K w={w0:8.2f}A Z={cand['z_static']:5.1f} | contrast={c_pct:+5.1f}% aboveP90={p90_pct:+5.1f}% sharp={sh_pct:+5.1f}% maskOR={mask_or} -> {verdict}", flush=True)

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

    print(f"\n{'='*80}\nAUDITING REMAINING MODE 2 SHORTLIST ROWS (13..{len(df_m2)} of {len(df_m2)})\n{'='*80}", flush=True)
    for idx, (_, cand) in enumerate(df_m2.iloc[12:].iterrows(), start=13):
        aid = str(cand["apogee_id"]).strip()
        w_rest = float(cand["w_rest_true"])
        w_topo = float(cand["w_topo_true"])
        vi = int(cand["visit_idx"])
        plate = str(cand["plate"]).replace(".0", "").strip()
        mjd = int(cand["mjd"])
        fib = int(cand["fiber"])
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        st = fetch_apstar(str(trow["telescope"]).strip(), str(trow["field"]).strip(), aid)
        p0 = int(np.searchsorted(st["wave"], w_rest))
        vf = st["v_flux"]
        other_idx = [i for i in range(vf.shape[0]) if i != vi]
        other_med = np.nanmedian(vf[other_idx], axis=0)
        bg_this = float(np.nanmedian(vf[vi, max(0, p0 - 30) : min(vf.shape[1], p0 + 31)]))
        bg_oth = float(np.nanmedian(other_med[max(0, p0 - 30) : min(vf.shape[1], p0 + 31)]))
        sc_f = (bg_this / bg_oth) if bg_oth > 0 else 1.0
        exc_bg = 100.0 * (float(vf[vi, p0]) - bg_this) / max(bg_this, 1e-12)
        oth_dip = 100.0 * (float(other_med[p0] * sc_f) - bg_this) / max(bg_this, 1e-12)
        verdict = "NEEDS_AP1D" if exc_bg >= 5.0 else ("TELLURIC_DIP_IN_OTHER_VISITS" if oth_dip < -5.0 else "LOW_CONTRAST_NOISE")
        print(f"  #{idx:2d} {aid} ({plate}-{mjd}-f{fib:03d}) w_topo={w_topo:8.2f}A Z={cand['z_diff']:5.1f} | exc_bg={exc_bg:+5.1f}% oth_dip={oth_dip:+5.1f}% -> {verdict}", flush=True)


def main() -> None:
    targets = pd.read_parquet("outputs/apogee/targets.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()
    deep_inspect_mode1_star("2M12462880+2620402", 15622.8405, targets)
    deep_inspect_mode2_star("2M14271910+5802422", "7807", 57828, 196, 15710.2827, 15709.6534, targets)
    audit_remaining_shortlist(targets)


if __name__ == "__main__":
    main()
