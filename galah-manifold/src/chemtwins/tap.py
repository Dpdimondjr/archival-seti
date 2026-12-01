"""Resumable Data Central TAP client for GALAH DR4 (galah_dr4.mainstartable + vacxmatchtable)."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

TAP_SYNC = "https://datacentral.org.au/vo/tap/sync"

ALL_ELEMENTS = [
    "c", "n", "o", "na", "mg", "al", "si", "k", "ca", "sc", "ti",
    "v", "cr", "mn", "co", "ni", "cu", "zn",
    "rb", "sr", "y", "zr", "mo", "ru", "ba", "la", "ce", "nd", "sm", "eu",
]

HEAVY_ELEMENTS = ["rb", "sr", "y", "zr", "mo", "ru", "ba", "la", "ce", "nd", "sm", "eu"]


def tap_query(adql: str, maxrec: int = 250_000, timeout: int = 120, retries: int = 4) -> pd.DataFrame:
    """Execute a synchronous ADQL query against Data Central TAP and return a DataFrame."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.post(
                TAP_SYNC,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "csv",
                    "MAXREC": str(maxrec),
                    "QUERY": adql,
                },
                timeout=timeout,
            )
            r.raise_for_status()
            txt = r.text
            if txt.lstrip().startswith("<") and "ERROR" in txt[:1500]:
                raise RuntimeError(f"TAP ADQL error: {txt[:600]}")
            return pd.read_csv(io.StringIO(txt), low_memory=False)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"TAP query failed after {retries} attempts: {last_err}") from last_err


def fetch_allsky_astrometry(out_path: Path, ra_step: int = 15) -> pd.DataFrame:
    """Fetch lightweight astrometry/kinematics/parameters for all GALAH DR4 stars with good parallax & SNR."""
    if out_path.exists():
        return pd.read_parquet(out_path)

    chunk_dir = out_path.parent / "astrom_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []

    for ra0 in range(0, 360, ra_step):
        ra1 = ra0 + ra_step
        cp = chunk_dir / f"ra_{ra0:03d}_{ra1:03d}.parquet"
        if cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        q = f"""
        SELECT m.sobject_id, m.gaiadr3_source_id, m.ra, m.dec,
               m.parallax, m.parallax_error, m.ruwe,
               x.pmra, x.pmra_error, x.pmdec, x.pmdec_error, x.non_single_star,
               m.rv_comp_1, m.e_rv_comp_1, m.rv_gaia_dr3, m.e_rv_gaia_dr3,
               m.teff, m.e_teff, m.logg, m.e_logg, m.fe_h, m.e_fe_h, m.flag_fe_h,
               m.vsini, m.flag_sp, m.flag_sp_fit, m.flag_red,
               m.snr_px_ccd1, m.snr_px_ccd2, m.snr_px_ccd3, m.snr_px_ccd4,
               m.phot_g_mean_mag, m.bp_rp, m.mass, m.age
        FROM galah_dr4.mainstartable AS m
        JOIN galah_dr4.vacxmatchtable AS x ON m.sobject_id = x.sobject_id
        WHERE m.ra >= {ra0} AND m.ra < {ra1}
          AND m.parallax > 0.4
          AND m.parallax > 5.0 * m.parallax_error
          AND m.snr_px_ccd3 >= 20
        """
        df = tap_query(q, maxrec=200_000, timeout=120)
        if len(df) >= 199_000:
            raise RuntimeError(f"Chunk RA [{ra0},{ra1}) hit MAXREC truncation ({len(df)} rows)!")
        df.to_parquet(cp, index=False)
        parts.append(df)
        print(f"  astrometry RA [{ra0:3d}, {ra1:3d}): {len(df):,} rows", flush=True)

    full = pd.concat(parts, ignore_index=True)
    full.to_parquet(out_path, index=False)
    return full


def fetch_full_abundances_for_sobjects(sobject_ids: Iterable[int], out_path: Path, batch_size: int = 350) -> pd.DataFrame:
    """Fetch ALL 30 GALAH DR4 elemental abundances, errors, flags, Li, and binary diagnostics for target stars."""
    ids = sorted({int(x) for x in sobject_ids})
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        if set(ids).issubset(set(existing["sobject_id"].astype(int))):
            return existing

    elem_cols = []
    for el in ALL_ELEMENTS:
        elem_cols.extend([f"{el}_fe", f"e_{el}_fe", f"flag_{el}_fe"])
    extra_cols = [
        "sobject_id", "gaiadr3_source_id", "tmass_id", "ra", "dec",
        "parallax", "parallax_error", "ruwe", "phot_g_mean_mag", "bp_rp", "W2mag", "ks_m",
        "teff", "e_teff", "logg", "e_logg", "fe_h", "e_fe_h", "flag_fe_h",
        "vmic", "vsini", "e_vsini", "chi2_sp", "flag_sp", "flag_sp_fit", "flag_red",
        "snr_px_ccd1", "snr_px_ccd2", "snr_px_ccd3", "snr_px_ccd4",
        "rv_comp_1", "e_rv_comp_1", "rv_comp_2", "rv_gaia_dr3", "e_rv_gaia_dr3", "sb2_rv_50",
        "a_li", "a_li_upp_lim", "e_a_li_low", "e_a_li_upp", "flag_a_li",
        "ew_h_alpha", "ew_h_beta", "mass", "age", "r_med",
    ]
    col_sql = ", ".join(extra_cols + elem_cols)

    parts: list[pd.DataFrame] = []
    for i in range(0, len(ids), batch_size):
        chunk = ",".join(map(str, ids[i : i + batch_size]))
        q = f"SELECT {col_sql} FROM galah_dr4.mainstartable WHERE sobject_id IN ({chunk})"
        df = tap_query(q, maxrec=5000, timeout=120)
        parts.append(df)
        print(f"  abundances batch {i // batch_size + 1}/{(len(ids) + batch_size - 1) // batch_size}: {len(df)} stars", flush=True)

    full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["sobject_id"])
    full.to_parquet(out_path, index=False)
    return full


def fetch_quiet_fgk_dwarfs(out_path: Path, ra_step: int = 30) -> pd.DataFrame:
    """Fetch ALL quiet solar-type FGK dwarfs in GALAH DR4 with clean heavy-element columns for Mode C3."""
    if out_path.exists():
        return pd.read_parquet(out_path)

    chunk_dir = out_path.parent / "fgk_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    elem_cols = []
    for el in ["c", "mg", "si", "ca", "ti", "ni"] + HEAVY_ELEMENTS:
        elem_cols.extend([f"{el}_fe", f"e_{el}_fe", f"flag_{el}_fe"])
    base_cols = [
        "sobject_id", "gaiadr3_source_id", "tmass_id", "ra", "dec",
        "parallax", "parallax_error", "ruwe", "phot_g_mean_mag", "bp_rp",
        "teff", "e_teff", "logg", "e_logg", "fe_h", "e_fe_h", "vsini", "chi2_sp",
        "snr_px_ccd1", "snr_px_ccd2", "snr_px_ccd3", "snr_px_ccd4",
        "rv_comp_1", "e_rv_comp_1", "rv_gaia_dr3", "sb2_rv_50", "a_li", "flag_a_li",
    ]
    col_sql = ", ".join(base_cols + elem_cols)

    parts: list[pd.DataFrame] = []
    for ra0 in range(0, 360, ra_step):
        ra1 = ra0 + ra_step
        cp = chunk_dir / f"fgk_{ra0:03d}_{ra1:03d}.parquet"
        if cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        q = f"""
        SELECT {col_sql}
        FROM galah_dr4.mainstartable
        WHERE ra >= {ra0} AND ra < {ra1}
          AND flag_sp = 0
          AND flag_fe_h = 0
          AND snr_px_ccd3 >= 40
          AND teff BETWEEN 5000 AND 6500
          AND logg >= 4.0
          AND vsini < 15
          AND ruwe < 1.4
        """
        df = tap_query(q, maxrec=100_000, timeout=120)
        if len(df) >= 99_000:
            raise RuntimeError(f"FGK chunk RA [{ra0},{ra1}) hit MAXREC truncation!")
        df.to_parquet(cp, index=False)
        parts.append(df)
        print(f"  quiet FGK RA [{ra0:3d}, {ra1:3d}): {len(df):,} stars", flush=True)

    full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["gaiadr3_source_id"])
    full.to_parquet(out_path, index=False)
    return full
