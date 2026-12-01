"""Fast in-memory streaming client for NASA Exoplanet Archive + MAST TESS SPOC (2-min, 20-sec, TPF)."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd
import requests

NEA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST_INVOKE = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"

# Standard TESS SPOC quality bitmask (keep clean cadences; exclude attitude tweak, safe mode,
# coarse point, Earth point, argabrightening, desat/momentum dump, cosmic ray, manual exclude, straylight)
TESS_HARD_QUALITY_MASK = (
    (1 << 0)   # Attitude tweak
    | (1 << 1) # Safe mode
    | (1 << 2) # Coarse point
    | (1 << 3) # Earth point
    | (1 << 4) # Argabrightening
    | (1 << 5) # Reaction wheel desaturation (momentum dump)
    | (1 << 7) # Manual exclude
    | (1 << 9) # Impulsive outlier
    | (1 << 11) # Straylight
)


def query_confirmed_transiting_planets(max_tmag: float = 13.5, timeout: int = 90) -> pd.DataFrame:
    """Query NASA Exoplanet Archive pscomppars for all confirmed transiting planets with TIC IDs."""
    adql = f"""
    SELECT pl_name, hostname, tic_id, ra, dec, sy_dist, sy_tmag, st_teff, st_rad, st_mass,
           pl_orbper, pl_tranmid, pl_trandur, pl_trandep, pl_rade, pl_insol, disc_facility
    FROM pscomppars
    WHERE tran_flag = 1
      AND tic_id IS NOT NULL
      AND pl_orbper IS NOT NULL
      AND pl_tranmid IS NOT NULL
      AND (sy_tmag IS NULL OR sy_tmag <= {float(max_tmag)})
    ORDER BY sy_tmag ASC
    """
    r = requests.get(NEA_TAP, params={"query": adql, "format": "csv"}, timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["tic_int"] = df["tic_id"].astype(str).str.replace("TIC", "", regex=False).str.strip().astype(np.int64)
    return df


def query_mast_spoc_obs(tic_ints: list[int], batch_size: int = 200, timeout: int = 90) -> pd.DataFrame:
    """Batch-query MAST CAOM for all SPOC timeseries observations (2-min & 20-sec) for a list of TIC IDs."""
    parts: list[pd.DataFrame] = []
    uniq = sorted({int(x) for x in tic_ints})
    for i in range(0, len(uniq), batch_size):
        chunk = [str(x) for x in uniq[i : i + batch_size]]
        payload = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,target_name,t_exptime,t_min,t_max,sequence_number,dataURL,provenance_name",
                "filters": [
                    {"paramName": "obs_collection", "values": ["TESS"]},
                    {"paramName": "provenance_name", "values": ["SPOC"]},
                    {"paramName": "dataproduct_type", "values": ["timeseries"]},
                    {"paramName": "target_name", "values": chunk},
                ],
            },
            "pagesize": 50000,
            "page": 1,
        }
        r = requests.post(MAST_INVOKE, data={"request": json.dumps(payload)}, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        rows = j.get("data", [])
        if rows:
            parts.append(pd.DataFrame(rows))
    if not parts:
        return pd.DataFrame(columns=["obs_id", "target_name", "t_exptime", "t_min", "t_max", "sequence_number", "dataURL"])
    df = pd.concat(parts, ignore_index=True).drop_duplicates("obs_id")
    df["dataURL"] = df["dataURL"].astype(str)
    # Keep strictly SPOC 2-min (*_lc.fits) and 20-sec (*_fast-lc.fits) light curves (exclude *_dvt.fits DV products!)
    df = df[df["dataURL"].str.endswith("_lc.fits") | df["dataURL"].str.endswith("_fast-lc.fits")].copy()
    df["tic_int"] = df["target_name"].astype(str).str.strip().astype(np.int64)
    df["t_exptime"] = pd.to_numeric(df["t_exptime"], errors="coerce")
    df["sector"] = pd.to_numeric(df["sequence_number"], errors="coerce").fillna(-1).astype(int)
    return df


def fetch_spoc_lightcurve(data_url: str, timeout: int = 45) -> dict[str, Any]:
    """Stream a single TESS SPOC light curve FITS file into memory (0 bytes written to disk)."""
    from astropy.io import fits

    last_err: Exception | None = None
    for _ in range(3):
        try:
            r = requests.get(MAST_DOWNLOAD, params={"uri": data_url}, timeout=timeout)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hdul:
                h0 = hdul[0].header
                h1 = hdul[1].header
                d = hdul[1].data

                time_btjd = np.asarray(d["TIME"], dtype=np.float64)
                pdcsap = np.asarray(d["PDCSAP_FLUX"], dtype=np.float64)
                pdcsap_err = np.asarray(d["PDCSAP_FLUX_ERR"], dtype=np.float64)
                sap = np.asarray(d["SAP_FLUX"], dtype=np.float64)
                sap_err = np.asarray(d["SAP_FLUX_ERR"], dtype=np.float64)
                sap_bkg = np.asarray(d["SAP_BKG"], dtype=np.float64)
                qual = np.asarray(d["QUALITY"], dtype=np.int64)
                mom_c1 = np.asarray(d["MOM_CENTR1"], dtype=np.float64) if "MOM_CENTR1" in d.names else np.full_like(time_btjd, np.nan)
                mom_c2 = np.asarray(d["MOM_CENTR2"], dtype=np.float64) if "MOM_CENTR2" in d.names else np.full_like(time_btjd, np.nan)

                good = (
                    ((qual & TESS_HARD_QUALITY_MASK) == 0)
                    & np.isfinite(time_btjd)
                    & np.isfinite(pdcsap)
                    & np.isfinite(pdcsap_err)
                    & (pdcsap > 0)
                    & (pdcsap_err > 0)
                )
                # Keep momentum-dump timestamps separately for proximity vetting!
                desat_times = time_btjd[(qual & (1 << 5)) != 0]
                desat_times = desat_times[np.isfinite(desat_times)]

                if good.sum() < 100:
                    raise RuntimeError(f"Too few valid cadences ({int(good.sum())})")

                t = time_btjd[good]
                f_pdc = pdcsap[good]
                e_pdc = pdcsap_err[good]
                f_sap = sap[good]
                e_sap = sap_err[good]
                bkg = sap_bkg[good]
                c1 = mom_c1[good]
                c2 = mom_c2[good]

                med_pdc = float(np.nanmedian(f_pdc))
                med_sap = float(np.nanmedian(f_sap[np.isfinite(f_sap) & (f_sap > 0)])) if np.any(np.isfinite(f_sap) & (f_sap > 0)) else med_pdc

                return {
                    "tic_id": int(h0.get("TICID", -1)),
                    "sector": int(h0.get("SECTOR", -1)),
                    "camera": int(h0.get("CAMERA", -1)),
                    "ccd": int(h0.get("CCD", -1)),
                    "tmag": float(h0.get("TESSMAG", np.nan)),
                    "crowdsap": float(h1.get("CROWDSAP", np.nan)),
                    "flfrcsap": float(h1.get("FLFRCSAP", np.nan)),
                    "bjd_offset": float(h1.get("BJDREFI", 2457000)) + float(h1.get("BJDREFF", 0.0)),
                    "cadence_s": float(np.nanmedian(np.diff(t)) * 86400.0),
                    "time_btjd": t,
                    "flux_pdc": f_pdc / med_pdc,
                    "err_pdc": e_pdc / med_pdc,
                    "flux_sap": np.where(np.isfinite(f_sap) & (f_sap > 0), f_sap / med_sap, np.nan),
                    "err_sap": np.where(np.isfinite(e_sap) & (e_sap > 0), e_sap / med_sap, np.nan),
                    "sap_bkg": bkg,
                    "mom_c1": c1,
                    "mom_c2": c2,
                    "desat_times": desat_times,
                    "data_url": data_url,
                }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to fetch {data_url}: {last_err}")


def fetch_spoc_tpf(lc_data_url: str, timeout: int = 60) -> dict[str, Any]:
    """Stream the matching SPOC Target Pixel File (TPF) into memory for 2D difference-image vetting."""
    from astropy.io import fits

    tpf_url = lc_data_url.replace("_lc.fits", "_tp.fits").replace("_fast-lc.fits", "_fast-tp.fits")
    r = requests.get(MAST_DOWNLOAD, params={"uri": tpf_url}, timeout=timeout)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as hdul:
        d = hdul[1].data
        ap = np.asarray(hdul[2].data, dtype=np.int32)
        return {
            "tpf_url": tpf_url,
            "time_btjd": np.asarray(d["TIME"], dtype=np.float64),
            "flux_cube": np.asarray(d["FLUX"], dtype=np.float32),
            "bkg_cube": np.asarray(d["FLUX_BKG"], dtype=np.float32),
            "quality": np.asarray(d["QUALITY"], dtype=np.int64),
            "aperture_mask": ap,  # bit 1 (value & 2) = optimal SPOC aperture
            "sector": int(hdul[0].header.get("SECTOR", -1)),
            "tic_id": int(hdul[0].header.get("TICID", -1)),
        }
