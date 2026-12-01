"""ESO Science Archive TAP and DataLink access for ESPRESSO and HARPS 1D spectra."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import requests
import pandas as pd

ESO_TAP_SYNC = "https://archive.eso.org/tap_obs/sync"
ESO_DATALINK = "https://archive.eso.org/datalink/links"
ESO_DATA_PORTAL = "https://dataportal.eso.org/dataPortal/file"


def tap_query(adql: str, timeout: int = 180, maxrec: int = 100000) -> pd.DataFrame:
    """Run a synchronous ADQL query against ESO's tap_obs endpoint and return a DataFrame."""
    resp = requests.post(
        ESO_TAP_SYNC,
        data={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "MAXREC": str(maxrec),
            "QUERY": adql,
        },
        timeout=timeout,
    )
    if not resp.ok:
        raise RuntimeError(f"ESO TAP HTTP {resp.status_code}: {resp.text[:1000]}")
    return pd.read_csv(io.StringIO(resp.text))


def query_spectra_near(
    ra_deg: float,
    dec_deg: float,
    collection: str = "ESPRESSO",
    radius_arcsec: float = 120.0,
    public_only: bool = True,
) -> pd.DataFrame:
    """Query public Phase-3 1D spectra (ESPRESSO or HARPS) near (ra_deg, dec_deg)."""
    radius_deg = radius_arcsec / 3600.0
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pub_clause = f"AND obs_release_date <= '{now_iso}'" if public_only else ""
    adql = f"""
    SELECT
        dp_id,
        target_name,
        s_ra,
        s_dec,
        t_min,
        t_max,
        t_exptime,
        em_min,
        em_max,
        em_res_power,
        snr,
        access_estsize,
        obs_collection,
        instrument_name,
        dataproduct_subtype,
        access_url,
        obs_release_date
    FROM ivoa.ObsCore
    WHERE obs_collection = '{collection}'
      AND dataproduct_type = 'spectrum'
      AND INTERSECTS(s_region, CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) = 1
      {pub_clause}
    ORDER BY t_min ASC
    """
    return tap_query(adql)


def query_espresso_spectra_near(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 30.0,
    public_only: bool = True,
) -> pd.DataFrame:
    """Backwards-compatible helper for ESPRESSO queries."""
    return query_spectra_near(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        collection="ESPRESSO",
        radius_arcsec=radius_arcsec,
        public_only=public_only,
    )


def query_all_public_summary(collection: str = "ESPRESSO", maxrec: int = 300000) -> pd.DataFrame:
    """Query all public 1D science spectra metadata for a given ESO collection."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    adql = f"""
    SELECT
        dp_id,
        target_name,
        s_ra,
        s_dec,
        t_min,
        t_exptime,
        em_res_power,
        snr,
        access_estsize,
        dataproduct_subtype,
        obs_release_date
    FROM ivoa.ObsCore
    WHERE obs_collection = '{collection}'
      AND dataproduct_type = 'spectrum'
      AND obs_release_date <= '{now_iso}'
    """
    return tap_query(adql, timeout=240, maxrec=maxrec)


def query_all_public_espresso_summary() -> pd.DataFrame:
    return query_all_public_summary(collection="ESPRESSO", maxrec=100000)
