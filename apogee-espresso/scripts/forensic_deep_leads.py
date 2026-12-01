"""Deep forensic inspection of the top APOGEE Deep Survey leads:
  1. Mode 2 survivor #2: 2M18590674+4455004 (CONFIRMED_EXOPLANET, 9984-58234-f059, 16185.66 A, Z=32, exc=+109%, ap1D=3/4!)
  2. Mode 2 survivor #15: 2M19424815+4627261 (KEPLER_K2_DEEP, 8674-57561-f173, 16798.17 A, Z=16.9, exc=+91%)
  3. Mode 1 #4: Kepler-417 (2M19351783+4246469, w=16045.90 A, Z=69.7, c=+107%, nfib=5) + Mode 1 #1-#3 (GC/Inner Galaxy)
  4. Multi-visit repeating Mode 2 confirmed exoplanet hosts: Kepler-151 (4 visits @ 15583 A) & Kepler-208 (3 visits @ 16682 A)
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


def inspect_ap1d_detail(tel: str, fld: str, plate: str, mjd: int, fib: int, w_topo: float) -> None:
    prefix_v = "asVisit" if tel == "lco25m" else "apVisit"
    exp_dir = "apogee-s" if tel == "lco25m" else "apogee-n"
    exp_pre = "as1D" if tel == "lco25m" else "ap1D"
    u_vis = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/{tel}/{fld}/{plate}/{mjd}/{prefix_v}-dr17-{plate}-{mjd}-{fib:03d}.fits"
    rv = requests.get(u_vis, timeout=45)
    rv.raise_for_status()
    chip = _chip_letter(w_topo)
    ci = {"a": 0, "b": 1, "c": 2}[chip]
    frames = []
    with fits.open(io.BytesIO(rv.content)) as hv:
        h0 = hv[0].header
        wv, fv, mv, skyv, telv = hv[4].data[ci], hv[1].data[ci], hv[3].data[ci], hv[5].data[ci], hv[7].data[ci]
        pv = int(np.argmin(np.abs(wv - w_topo)))
        bg = float(np.nanmedian(fv[max(0, pv - 30) : min(len(fv), pv + 31)]))
        print(f"    apVisit ({plate}-{mjd}-f{fib:03d}, chip={chip}, px={pv}, w={wv[pv]:.2f}A, bg={bg:.1f}, starflag={h0.get('STARFLAG')}):")
        print("      flux[-5..+5]:", [round(float(x), 1) for x in fv[pv - 5 : pv + 6]])
        print("      mask[-5..+5]:", [int(x) for x in mv[pv - 5 : pv + 6]])
        print("      sky [-5..+5]:", [round(float(x), 1) for x in skyv[pv - 5 : pv + 6]])
        print("      tell[-5..+5]:", [round(float(x), 3) for x in telv[pv - 5 : pv + 6]])
        # Check ALL 8 frames + header keys
        for k in h0.keys():
            if k.startswith("FRAME") and str(h0[k]).strip().isdigit() and int(h0[k]) > 0:
                frames.append(int(h0[k]))
    frames.sort()
    print(f"    ap1D frames ({len(frames)}): {frames}")
    for fr in frames[:8]:
        u1 = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/{exp_dir}/{mjd}/{exp_pre}-{chip}-{fr:08d}.fits"
        r1 = requests.get(u1, timeout=45)
        if not r1.ok:
            print(f"      frame {fr}: HTTP {r1.status_code}")
            continue
        with fits.open(io.BytesIO(r1.content)) as h1:
            row = 300 - fib
            w1, f1, e1, m1 = h1[4].data[row], h1[1].data[row], h1[2].data[row], h1[3].data[row]
            p1 = int(np.argmin(np.abs(w1 - w_topo)))
            bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
            mad1 = float(1.4826 * np.nanmedian(np.abs(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)] - bg1)))
            sig1 = max(mad1, float(e1[p1]) if np.isfinite(e1[p1]) and e1[p1] > 0 else 1.0, 1.0)
            pk1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]))
            # Check wider adjacent fibers (-3..+3) AND check sky fibers across the plate at col p1!
            adj = {}
            for df in (-2, -1, 1, 2):
                af = fib + df
                if 1 <= af <= 300:
                    fa = h1[1].data[300 - af]
                    bga = float(np.nanmedian(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)]))
                    pka = float(np.nanmax(fa[max(0, p1 - 2) : min(len(fa), p1 + 3)]))
                    adj[f"f{af}({df:+d})"] = (round(bga / max(bg1, 1e-12), 2), round(pka / max(bga, 1e-12), 2) if bga > 0 else 0.0)
            # How many of ALL 300 fibers on this plate spike > +30% at col p1?!
            all_f = h1[1].data
            all_bg = np.nanmedian(all_f[:, max(0, p1 - 25) : min(all_f.shape[1], p1 + 26)], axis=1)
            all_pk = np.nanmax(all_f[:, max(0, p1 - 2) : min(all_f.shape[1], p1 + 3)], axis=1)
            n_plate_spike = int(np.sum((all_bg > 50) & ((all_pk - all_bg) / np.maximum(all_bg, 1.0) > 0.25)))
            print(
                f"      fr {fr} dith={h1[0].header.get('DITHPIX')} col={p1} w={w1[p1]:.2f} bg={bg1:.1f} "
                f"pk={100*(pk1-bg1)/max(bg1,1e-12):+.1f}% SNR={(pk1-bg1)/sig1:.1f} plate300_sp={n_plate_spike} "
                f"f[-3..+3]={[round(float(x),1) for x in f1[p1-3:p1+4]]} mask={[int(x) for x in m1[p1-3:p1+4]]} adj={adj}",
                flush=True,
            )


def main() -> None:
    targets = pd.read_parquet("outputs/apogee_deep/targets_deep.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()

    # 1. Mode 2 survivor #2: 2M18590674+4455004 (CONFIRMED_EXOPLANET!)
    for aid, plate, mjd, fib, w_topo, label in [
        ("2M18590674+4455004", "9984", 58234, 59, 16185.66, "MODE 2 #2 CONFIRMED_EXOPLANET"),
        ("2M19424815+4627261", "8674", 57561, 173, 16798.17, "MODE 2 #15 KEPLER_K2_DEEP"),
    ]:
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        print(f"\n{'='*80}\n{label}: {aid} ({trow['hostname']}, d={trow['dist_pc']:.0f}pc, Teff={trow['rv_teff']:.0f}K)\n{'='*80}", flush=True)
        st = fetch_apstar(trow["telescope"], trow["field"], aid)
        p0 = int(np.argmin(np.abs(st["wave"] - w_topo)))
        print(f"  vhelio_avg={st['vhelio_avg']:.2f}, nvisits={len(st['visits'])}")
        for i, vm in enumerate(st["visits"]):
            w_r = w_topo / (1.0 + (st["vhelio_avg"] - vm["bc_kms"]) / C_KMS)
            pr = int(np.searchsorted(st["wave"], w_r))
            vf = st["v_flux"][i]
            bg = float(np.nanmedian(vf[pr - 30 : pr + 31]))
            pk = float(np.nanmax(vf[pr - 2 : pr + 3]))
            if str(vm["plate"]).strip() == plate and int(vm["mjd"]) == mjd or (pk - bg) / max(bg, 1e-12) > 0.15:
                print(
                    f"  Visit {i:2d}: {vm['plate']}-{vm['mjd']}-f{vm['fiber']:03d} BC={vm['bc_kms']:+6.2f} SNR={vm['snr']:5.1f} "
                    f"pk={100*(pk-bg)/max(bg,1e-12):+6.1f}% f[-3..+3]={[round(float(x),1) for x in vf[pr-3:pr+4]]} "
                    f"sky[-2..+2]={[round(float(x),1) for x in st['v_sky'][i, pr-2:pr+3]]} mask={[int(x) for x in st['v_mask'][i, pr-2:pr+3]]}"
                )
        inspect_ap1d_detail(str(trow["telescope"]).strip(), str(trow["field"]).strip(), plate, mjd, fib, w_topo)

    # 2. Check Mode 1 #1-#4 (why did ap1D=0/8 happen on Kepler-417 & 3 GC stars?!)
    print(f"\n{'='*80}\nMODE 1 #1-#4 MULTI-VISIT CHECK (Kepler-417 + 3 GC/Inner-Galaxy stars)\n{'='*80}", flush=True)
    for aid, w_rest in [
        ("2M19351783+4246469", 16045.90),  # Kepler-417
        ("2M17341788-2757189", 16667.48),
        ("2M17463493-2821398", 16092.52),
        ("2M17473091-2834544", 15768.34),
    ]:
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        st = fetch_apstar(trow["telescope"], trow["field"], aid)
        p0 = int(np.searchsorted(st["wave"], w_rest))
        print(f"\n  {aid} ({trow['sample_tag']}, {trow['hostname']}, Teff={trow['rv_teff']:.0f}K, vhelio={st['vhelio_avg']:.2f}) @ w_rest={w_rest:.2f}A:")
        for i, vm in enumerate(st["visits"][:8]):
            vf = st["v_flux"][i]
            bg = float(np.nanmedian(vf[p0 - 30 : p0 + 31]))
            w_t = w_rest * (1.0 + (st["vhelio_avg"] - vm["bc_kms"]) / C_KMS)
            print(
                f"    v{i:2d}: {vm['plate']}-{vm['mjd']}-f{vm['fiber']:03d} BC={vm['bc_kms']:+6.2f} w_topo={w_t:.2f}A "
                f"bg={bg:6.1f} f[-3..+3]={[round(float(x),1) for x in vf[p0-3:p0+4]]} "
                f"sky[-1..+1]={[round(float(x),1) for x in st['v_sky'][i, p0-1:p0+2]]} mask={[int(x) for x in st['v_mask'][i, p0-1:p0+2]]}"
            )

    # 3. Check multi-visit repeating Mode 2 exoplanet hosts: Kepler-151 & Kepler-208!
    print(f"\n{'='*80}\nMULTI-VISIT REPEATING MODE 2 CONFIRMED EXOPLANET HOSTS: Kepler-151 & Kepler-208\n{'='*80}", flush=True)
    for aid, w_rest, label in [
        ("2M19283906+4101236", 15583.18, "Kepler-151"),
        ("2M19353364+4231408", 16682.00, "Kepler-208"),
    ]:
        trow = targets[targets["apogee_id"] == aid].iloc[0]
        st = fetch_apstar(trow["telescope"], trow["field"], aid)
        p0 = int(np.searchsorted(st["wave"], w_rest))
        print(f"\n  {label} ({aid}, Teff={trow['rv_teff']:.0f}K, vhelio={st['vhelio_avg']:.2f}) @ w_rest={w_rest:.2f}A:")
        for i, vm in enumerate(st["visits"]):
            vf = st["v_flux"][i]
            bg = float(np.nanmedian(vf[p0 - 30 : p0 + 31]))
            pk = float(np.nanmax(vf[p0 - 2 : p0 + 3]))
            exc = 100.0 * (pk - bg) / max(bg, 1e-12)
            w_t = w_rest * (1.0 + (st["vhelio_avg"] - vm["bc_kms"]) / C_KMS)
            if exc > 20.0 or i < 3:
                print(
                    f"    v{i:2d}: {vm['plate']}-{vm['mjd']}-f{vm['fiber']:03d} BC={vm['bc_kms']:+6.2f} w_topo={w_t:.2f}A "
                    f"exc={exc:+6.1f}% f[-2..+2]={[round(float(x),1) for x in vf[p0-2:p0+3]]} "
                    f"sky={st['v_sky'][i, p0]:.1f} mask={[int(x) for x in st['v_mask'][i, p0-1:p0+2]]}"
                )


if __name__ == "__main__":
    main()
