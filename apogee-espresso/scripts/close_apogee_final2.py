"""Decisive closure check on:
1. Mode 1 survivor 2M12462880+2620402 (fiber 28, chip c, col 605-606): check dither pixel lock
   and check OTHER independent stars on apo25m fiber 28!
2. Mode 2 #18 survivor 2M08133481+2811375 (8942-57481-f230) at 16799.35 A: apVisit + ap1D + adj fibers.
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

SDSS_SQL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"


def check_fiber28_boxcar() -> None:
    print("=== CHECK 1: 2M12462880+2620402 — ap1D PIXEL-BY-PIXEL (col 601..610) ACROSS DITHERS ===")
    for fr in (32910088, 32910089, 32910090, 32910091):
        u = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/apogee-n/58853/ap1D-c-{fr:08d}.fits"
        r = requests.get(u, timeout=45)
        r.raise_for_status()
        with fits.open(io.BytesIO(r.content)) as h:
            dith = float(h[0].header.get("DITHPIX", np.nan))
            row = 300 - 28
            w = h[4].data[row][601:611]
            f = h[1].data[row][601:611]
            m = h[3].data[row][601:611]
            bg = float(np.nanmedian(h[1].data[row][580:630]))
            print(f"  frame {fr} dith={dith:6.3f} bg={bg:7.1f}:")
            print("    col :", list(range(601, 611)))
            print("    wave:", [round(float(x), 2) for x in w])
            print("    f/bg:", [round(float(x) / bg, 3) for x in f])
            print("    mask:", [int(x) for x in m])

    print("\n=== CHECK 2: OTHER COMPLETELY DIFFERENT STARS ON apo25m FIBER 28 (DIFFERENT PLATES/MJDs) ===")
    sql = """
    SELECT TOP 6 apogee_id, plate, mjd, fiberid, field, snr, telescope
    FROM apogeeVisit
    WHERE telescope = 'apo25m' AND fiberid = 28 AND mjd BETWEEN 58500 AND 59100
      AND plate != '11939' AND snr > 80
    ORDER BY mjd DESC
    """
    r = requests.get(SDSS_SQL, params={"cmd": sql, "format": "json"}, timeout=45)
    r.raise_for_status()
    rows = r.json()[0]["Rows"]
    for row in rows[:5]:
        aid = str(row["apogee_id"]).strip()
        pl = str(row["plate"]).strip()
        mjd = int(row["mjd"])
        fld = str(row["field"]).strip()
        uv = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/apo25m/{fld}/{pl}/{mjd}/apVisit-dr17-{pl}-{mjd}-028.fits"
        rv = requests.get(uv, timeout=45)
        if not rv.ok:
            print(f"  {aid} ({pl}-{mjd}-f028): HTTP {rv.status_code}")
            continue
        with fits.open(io.BytesIO(rv.content)) as hv:
            wv = hv[4].data[2]  # chip c
            fv = hv[1].data[2]
            mv = hv[3].data[2]
            pv = int(np.argmin(np.abs(wv - 15619.75)))
            bg = float(np.nanmedian(fv[max(0, pv - 30) : min(len(fv), pv + 31)]))
            seg = [round(float(x) / bg, 3) for x in fv[pv - 4 : pv + 5]]
            mseg = [int(x) for x in mv[pv - 4 : pv + 5]]
            print(f"  {aid} ({pl}-{mjd}-f028, fld={fld}, SNR={row['snr']:.0f}) @ w={wv[pv]:.2f}A (px={pv}): f/bg[-4..+4]={seg} mask={mseg}")


def check_mode2_18() -> None:
    print("\n=== CHECK 3: MODE 2 #18 — 2M08133481+2811375 (8942-57481-f230) @ w_topo=16799.35 A ===")
    targets = pd.read_parquet("outputs/apogee/targets.parquet").drop_duplicates("apogee_id")
    targets["apogee_id"] = targets["apogee_id"].astype(str).str.strip()
    trow = targets[targets["apogee_id"] == "2M08133481+2811375"].iloc[0]
    tel, fld = str(trow["telescope"]).strip(), str(trow["field"]).strip()
    plate, mjd, fib = "8942", 57481, 230
    w_topo = 16799.35
    uv = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/{tel}/{fld}/{plate}/{mjd}/apVisit-dr17-{plate}-{mjd}-{fib:03d}.fits"
    rv = requests.get(uv, timeout=45)
    rv.raise_for_status()
    frames = []
    with fits.open(io.BytesIO(rv.content)) as hv:
        h0 = hv[0].header
        wv = hv[4].data[0]  # chip a (red)
        fv = hv[1].data[0]
        mv = hv[3].data[0]
        skyv = hv[5].data[0]
        telv = hv[7].data[0]
        pv = int(np.argmin(np.abs(wv - w_topo)))
        bg = float(np.nanmedian(fv[max(0, pv - 25) : min(len(fv), pv + 26)]))
        print(f"  apVisit px={pv} w={wv[pv]:.2f}A bg={bg:.1f} starflag={h0.get('STARFLAG')}")
        print("  flux[-4..+4]:", [round(float(x), 1) for x in fv[pv - 4 : pv + 5]])
        print("  mask[-4..+4]:", [int(x) for x in mv[pv - 4 : pv + 5]])
        print("  sky [-4..+4]:", [round(float(x), 1) for x in skyv[pv - 4 : pv + 5]])
        print("  tell[-4..+4]:", [round(float(x), 3) for x in telv[pv - 4 : pv + 5]])
        for k in h0.keys():
            if k.startswith("FRAME") and str(h0[k]).strip().isdigit() and int(h0[k]) > 0:
                frames.append(int(h0[k]))
    frames.sort()
    for fr in frames[:8]:
        u1 = f"https://data.sdss.org/sas/dr17/apogee/spectro/redux/dr17/exposures/apogee-n/{mjd}/ap1D-a-{fr:08d}.fits"
        r1 = requests.get(u1, timeout=45)
        if not r1.ok:
            print(f"  ap1D {fr}: HTTP {r1.status_code}")
            continue
        with fits.open(io.BytesIO(r1.content)) as h1:
            row = 300 - fib
            w1 = h1[4].data[row]
            f1 = h1[1].data[row]
            e1 = h1[2].data[row]
            m1 = h1[3].data[row]
            p1 = int(np.argmin(np.abs(w1 - w_topo)))
            bg1 = float(np.nanmedian(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)]))
            mad1 = float(1.4826 * np.nanmedian(np.abs(f1[max(0, p1 - 25) : min(len(f1), p1 + 26)] - bg1)))
            sig1 = max(mad1, float(e1[p1]) if np.isfinite(e1[p1]) and e1[p1] > 0 else 1.0, 1.0)
            pk1 = float(np.nanmax(f1[max(0, p1 - 2) : min(len(f1), p1 + 3)]))
            adj = {}
            for df in (-1, 1):
                af = fib + df
                fa = h1[1].data[300 - af]
                ma = h1[3].data[300 - af]
                bga = float(np.nanmedian(fa[max(0, p1 - 25) : min(len(fa), p1 + 26)]))
                adj[f"f{af}"] = (
                    round(bga / max(bg1, 1e-12), 2),
                    round(float(np.nanmin(fa[p1 - 2 : p1 + 3])) / max(bga, 1e-12), 2) if bga > 0 else 0.0,
                    round(float(np.nanmax(fa[p1 - 2 : p1 + 3])) / max(bga, 1e-12), 2) if bga > 0 else 0.0,
                    int(np.bitwise_or.reduce(ma[p1 - 2 : p1 + 3])),
                )
            print(
                f"  ap1D {fr} (dith={h1[0].header.get('DITHPIX')} col={p1} w={w1[p1]:.2f}): "
                f"peak={100*(pk1-bg1)/max(bg1,1e-12):+.1f}% SNR={(pk1-bg1)/sig1:.1f} "
                f"f[-3..+3]={[round(float(x),1) for x in f1[p1-3:p1+4]]} mask={[int(x) for x in m1[p1-3:p1+4]]} adj={adj}"
            )


if __name__ == "__main__":
    check_fiber28_boxcar()
    check_mode2_18()
