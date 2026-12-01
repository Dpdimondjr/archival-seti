"""Inventory high-value d > 150 pc APOGEE DR17 target populations:
  1. Confirmed Exoplanet Hosts (NASA Exoplanet Archive pscomppars cross-matched to apogeeStar)
  2. Dedicated Kepler KOI / K2 / TESS multi-visit APOGEE targets
  3. Galactic Center & Inner Galactic Plane (|l| <= 15 deg, |b| <= 3 deg, high extinction)
"""

from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests

SDSS_SQL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
NEA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def sql_query(sql: str) -> pd.DataFrame:
    r = requests.get(SDSS_SQL, params={"cmd": sql, "format": "json"}, timeout=90)
    r.raise_for_status()
    j = r.json()
    rows = j[0].get("Rows", []) if j else []
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = Path("outputs/apogee_deep")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Count Galactic Center / Inner Plane multi-visit stars at various cuts
    print("=== 1. GALACTIC CENTER & INNER PLANE INVENTORY ===", flush=True)
    for label, cond in [
        ("GC Core (|l|<=3, |b|<=1.5, nv>=3, snr>=50)", "(glon<=3 OR glon>=357) AND ABS(glat)<=1.5 AND nvisits>=3 AND snr>=50"),
        ("GC Wide (|l|<=10, |b|<=2, nv>=3, snr>=80)", "(glon<=10 OR glon>=350) AND ABS(glat)<=2.0 AND nvisits>=3 AND snr>=80"),
        ("Inner Bulge/Plane (|l|<=15, |b|<=3, nv>=3, snr>=100)", "(glon<=15 OR glon>=345) AND ABS(glat)<=3.0 AND nvisits>=3 AND snr>=100"),
        ("Inner Bulge/Plane (|l|<=15, |b|<=3, nv>=5, snr>=80)", "(glon<=15 OR glon>=345) AND ABS(glat)<=3.0 AND nvisits>=5 AND snr>=80"),
        ("Kepler KOI fields (field LIKE 'K%' AND nv>=5 AND snr>=50)", "(field LIKE 'K0%' OR field LIKE 'K1%' OR field LIKE 'K2%' OR field LIKE 'KEPLER%') AND nvisits>=5 AND snr>=50"),
    ]:
        df = sql_query(f"SELECT COUNT(DISTINCT apogee_id) AS n_stars, SUM(nvisits) AS n_vis FROM apogeeStar WHERE {cond}")
        print(f"  {label}: {int(df['n_stars'].iloc[0]):,} stars, {int(df['n_vis'].iloc[0] or 0):,} visits", flush=True)

    # 2. Fetch NASA Exoplanet Archive confirmed hosts and cross-match to APOGEE DR17!
    print("\n=== 2. CONFIRMED EXOPLANET HOSTS IN APOGEE DR17 ===", flush=True)
    adql = """
    SELECT hostname, COUNT(*) AS n_planets, AVG(ra) AS ra, AVG(dec) AS dec,
           AVG(sy_dist) AS sy_dist, MIN(pl_orbper) AS min_per_d, MAX(pl_orbper) AS max_per_d
    FROM pscomppars
    WHERE ra IS NOT NULL AND dec IS NOT NULL
    GROUP BY hostname
    """
    rn = requests.get(NEA_TAP, params={"query": adql, "format": "csv"}, timeout=90)
    rn.raise_for_status()
    hosts = pd.read_csv(io.StringIO(rn.text))
    print(f"  NASA Exoplanet Archive unique confirmed hosts: {len(hosts):,}", flush=True)

    # Fetch all APOGEE DR17 stars with nvisits >= 2 and snr >= 30 in batches? Wait — apogeeStar has ~650k rows,
    # even faster: query APOGEE stars in Kepler/K2/TESS or match via SkyServer in chunks of 300 hosts using RA/Dec box!
    # Actually, let's check how many total apogeeStar rows have nvisits >= 2 & snr >= 30, or query via SkyServer
    # by uploading a quick VALUES table? SkyServer supports RA/Dec OR clauses in chunks of ~100 hosts in ~25 fast queries!
    # Wait: even cleaner — let's pull all unique (apogee_id, ra, dec) for stars matching Kepler/K2/TESS OR do a fast
    # spatial cross-match against a binned SkyServer query! Wait: how many rows in apogeeStar have nvisits >= 2 and snr >= 30?
    df_tot = sql_query("SELECT COUNT(*) AS n FROM apogeeStar WHERE nvisits >= 2 AND snr >= 30")
    print(f"  Total APOGEE DR17 apogeeStar rows (nv>=2, snr>=30): {int(df_tot['n'].iloc[0]):,}", flush=True)

    # Fast exact cross-match via parallel GET in small batches (18 hosts -> URL < 1800 chars)!
    from concurrent.futures import ThreadPoolExecutor

    batches = [hosts.iloc[i : i + 18] for i in range(0, len(hosts), 18)]

    def _run_batch(sub: pd.DataFrame) -> pd.DataFrame:
        conds = []
        for _, h in sub.iterrows():
            ra0, dec0 = float(h["ra"]), float(h["dec"])
            dra = 0.0015 / max(np.cos(np.deg2rad(dec0)), 0.1)
            conds.append(f"(ra BETWEEN {ra0 - dra:.5f} AND {ra0 + dra:.5f} AND dec BETWEEN {dec0 - 0.0015:.5f} AND {dec0 + 0.0015:.5f})")
        sql = (
            "SELECT apogee_id, telescope, field, ra, dec, glon, glat, snr, nvisits, "
            "rv_teff, rv_logg, vhelio_avg, starflag, gaiaedr3_parallax, gaiaedr3_r_med_geo "
            f"FROM apogeeStar WHERE nvisits >= 2 AND snr >= 30 AND ({' OR '.join(conds)})"
        )
        for attempt in range(2):
            try:
                return sql_query(sql)
            except Exception:
                if attempt == 1:
                    return pd.DataFrame()
        return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=10) as ex:
        matched_parts = [df for df in ex.map(_run_batch, batches) if len(df)]

    # Also pull the GC/Inner-Plane and Kepler/KOI catalogs so we can build the unified targets_deep.parquet!
    print("\n=== 3. FETCHING GALACTIC CENTER + INNER PLANE + KEPLER KOI CATALOGS ===", flush=True)
    df_gc = sql_query(
        """
        SELECT apogee_id, telescope, field, ra, dec, glon, glat, snr, nvisits,
               rv_teff, rv_logg, vhelio_avg, starflag, gaiaedr3_parallax, gaiaedr3_r_med_geo
        FROM apogeeStar
        WHERE (
            ((glon <= 3.0 OR glon >= 357.0) AND ABS(glat) <= 1.5 AND nvisits >= 3 AND snr >= 50)
            OR ((glon <= 15.0 OR glon >= 345.0) AND ABS(glat) <= 3.0 AND nvisits >= 3 AND snr >= 100)
        )
        ORDER BY snr DESC
        """
    )
    df_gc["apogee_id"] = df_gc["apogee_id"].astype(str).str.strip()
    df_gc = df_gc.sort_values(["nvisits", "snr"], ascending=False).drop_duplicates("apogee_id")
    df_gc["sample_tag"] = np.where(
        ((df_gc["glon"] <= 3.0) | (df_gc["glon"] >= 357.0)) & (df_gc["glat"].abs() <= 1.5),
        "GC_CORE",
        "INNER_GALAXY",
    )
    df_gc.to_parquet(out_dir / "galactic_center_apogee.parquet", index=False)
    print(f"  GC_CORE + INNER_GALAXY unique stars: {len(df_gc):,} ({int(df_gc['nvisits'].sum()):,} visits) | GC_CORE={(df_gc['sample_tag']=='GC_CORE').sum():,}", flush=True)

    df_kep = sql_query(
        """
        SELECT apogee_id, telescope, field, ra, dec, glon, glat, snr, nvisits,
               rv_teff, rv_logg, vhelio_avg, starflag, gaiaedr3_parallax, gaiaedr3_r_med_geo
        FROM apogeeStar
        WHERE (field LIKE 'K0%' OR field LIKE 'K1%' OR field LIKE 'K2%' OR field LIKE 'KEPLER%')
          AND nvisits >= 6 AND snr >= 50
        ORDER BY nvisits DESC, snr DESC
        """
    )
    df_kep["apogee_id"] = df_kep["apogee_id"].astype(str).str.strip()
    df_kep = df_kep.sort_values(["nvisits", "snr"], ascending=False).drop_duplicates("apogee_id")
    df_kep["sample_tag"] = "KEPLER_K2_DEEP"
    df_kep.to_parquet(out_dir / "kepler_deep_apogee.parquet", index=False)
    print(f"  KEPLER_K2_DEEP (nv>=6, snr>=50) unique stars: {len(df_kep):,} ({int(df_kep['nvisits'].sum()):,} visits)", flush=True)

    if matched_parts:
        apo_exo = pd.concat(matched_parts, ignore_index=True).drop_duplicates(["apogee_id", "telescope", "field"])
        # Exact angular match < 3 arcsec to attach hostname & n_planets
        from scipy.spatial import cKDTree
        def to_xyz(ra_d, dec_d):
            r = np.deg2rad(ra_d); d = np.deg2rad(dec_d)
            return np.column_stack([np.cos(d)*np.cos(r), np.cos(d)*np.sin(r), np.sin(d)])
        tree = cKDTree(to_xyz(hosts["ra"].values, hosts["dec"].values))
        dist_rad, idx = tree.query(to_xyz(apo_exo["ra"].values, apo_exo["dec"].values))
        sep_arcsec = np.rad2deg(dist_rad) * 3600.0
        apo_exo["sep_arcsec"] = sep_arcsec
        apo_exo["hostname"] = hosts["hostname"].values[idx]
        apo_exo["n_planets"] = hosts["n_planets"].values[idx]
        apo_exo["sy_dist_pc"] = hosts["sy_dist"].values[idx]
        apo_exo = apo_exo[apo_exo["sep_arcsec"] <= 3.0].sort_values(["nvisits", "snr"], ascending=False)
        apo_exo = apo_exo.drop_duplicates("apogee_id")
        apo_exo.to_parquet(out_dir / "exoplanet_hosts_apogee.parquet", index=False)
        print(f"  EXACT MATCHED CONFIRMED EXOPLANET HOSTS IN APOGEE DR17 (nv>=2, snr>=30): {len(apo_exo):,} unique hosts ({int(apo_exo['n_planets'].sum()):,} confirmed planets, {int(apo_exo['nvisits'].sum()):,} visits)!", flush=True)
        print(f"    nv >= 3: {(apo_exo['nvisits']>=3).sum():,} hosts | d > 150 pc: {(apo_exo['sy_dist_pc']>150).sum():,} hosts | max nvisits: {int(apo_exo['nvisits'].max())}", flush=True)
        print("    Top 10 by nvisits:", flush=True)
        print(apo_exo[["hostname", "apogee_id", "n_planets", "sy_dist_pc", "nvisits", "snr", "field"]].head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
