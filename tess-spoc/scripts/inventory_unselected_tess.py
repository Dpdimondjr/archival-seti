"""Inventory two genuinely unsearched / unselected TESS SPOC populations:
  1. WEIRD_TOI_BIN: TESS TOIs dispositioned APC (Ambiguous), FP (False Positive), or PC with pl_orbper IS NULL (single-transits!)
  2. UNSELECTED_50PC: ALL nearby stars within d <= 50 pc (plx >= 20 mas, Tmag <= 13.5) with TESS SPOC 2-min / 20-sec data
     (zero planet pre-selection; directly overlaps Gaia DR4 100 pc gray-dimming run!)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import requests

from tessseti.mast import MAST_INVOKE, NEA_TAP, query_mast_spoc_obs


def query_weird_tois(timeout: int = 90) -> pd.DataFrame:
    adql = """
    SELECT toi, tid, tfopwg_disp, ra, dec, st_tmag, st_dist, st_teff, st_rad,
           pl_orbper, pl_tranmid, pl_trandurh, pl_trandep, toi_created
    FROM toi
    WHERE tid IS NOT NULL
      AND (
          pl_orbper IS NULL
          OR tfopwg_disp IN ('APC', 'FP', 'FA')
      )
      AND (st_tmag IS NULL OR st_tmag <= 13.5)
    ORDER BY st_tmag ASC
    """
    r = requests.get(NEA_TAP, params={"query": adql, "format": "csv"}, timeout=timeout)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["tic_int"] = df["tid"].astype(np.int64)
    df["weird_subtag"] = np.where(
        df["pl_orbper"].isna(),
        "SINGLE_TRANSIT_TOI",
        "TOI_" + df["tfopwg_disp"].astype(str).str.strip(),
    )
    return df


def query_tic_nearby_50pc(min_plx_mas: float = 20.0, max_tmag: float = 13.5, timeout: int = 120) -> pd.DataFrame:
    """Query MAST TIC v8.2 for all nearby stars within 50 pc (plx >= 20 mas, Tmag <= 13.5)."""
    payload = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,ra,dec,plx,e_plx,Tmag,Teff,rad,GAIA,lumclass,disposition",
            "filters": [
                {"paramName": "plx", "values": [{"min": float(min_plx_mas), "max": 1000.0}]},
                {"paramName": "Tmag", "values": [{"min": -2.0, "max": float(max_tmag)}]},
            ],
        },
        "pagesize": 50000,
        "page": 1,
    }
    r = requests.post(MAST_INVOKE, data={"request": json.dumps(payload)}, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    rows = j.get("data", [])
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    df["tic_int"] = pd.to_numeric(df["ID"], errors="coerce").dropna().astype(np.int64)
    df["plx"] = pd.to_numeric(df["plx"], errors="coerce")
    df["e_plx"] = pd.to_numeric(df["e_plx"], errors="coerce")
    df["Tmag"] = pd.to_numeric(df["Tmag"], errors="coerce")
    df["Teff"] = pd.to_numeric(df["Teff"], errors="coerce")
    # Clean parallax quality cut (plx/e_plx >= 10) and exclude known DUPLICATE TIC entries
    ok = (
        df["plx"].notna()
        & df["e_plx"].notna()
        & (df["e_plx"] > 0)
        & ((df["plx"] / df["e_plx"]) >= 10.0)
        & (df["disposition"].fillna("") != "DUPLICATE")
    )
    df = df[ok].copy()
    df["dist_pc"] = 1000.0 / df["plx"]
    return df.sort_values("dist_pc").drop_duplicates("tic_int").reset_index(drop=True)


def main() -> None:
    out_dir = Path("outputs/unselected")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Querying NASA TOI table for SINGLE-TRANSIT / APC / FP weird TOIs (Tmag <= 13.5)...", flush=True)
    wtoi = query_weird_tois()
    print(f"   Weird TOI rows: {len(wtoi):,} across {wtoi['tic_int'].nunique():,} unique TICs", flush=True)
    print("   Breakdown:", wtoi.drop_duplicates("tic_int")["weird_subtag"].value_counts().to_dict(), flush=True)

    print("\n2. Querying MAST TIC v8.2 for ALL unselected nearby stars (d <= 50 pc, Tmag <= 13.5)...", flush=True)
    near = query_tic_nearby_50pc(min_plx_mas=20.0, max_tmag=13.5)
    print(f"   Nearby 50 pc TIC stars (plx/e_plx >= 10): {len(near):,} (dist {near['dist_pc'].min():.2f}–{near['dist_pc'].max():.2f} pc)", flush=True)

    # Combine unique TICs and exclude TICs we already swept in Track 3 confirmed-planet run
    done_prev_path = Path("outputs/survey/done_tics.txt")
    done_prev = {int(x.strip()) for x in done_prev_path.read_text().splitlines() if x.strip().isdigit()} if done_prev_path.exists() else set()

    all_tics = sorted((set(wtoi["tic_int"].tolist()) | set(near["tic_int"].tolist())) - done_prev)
    print(f"\n3. Batch-querying MAST CAOM for SPOC 2-min & 20-sec light curves across {len(all_tics):,} new TICs...", flush=True)
    # Parallel batch query (6 threads) for speed
    from concurrent.futures import ThreadPoolExecutor
    chunks = [all_tics[i : i + 250] for i in range(0, len(all_tics), 250)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        obs_parts = list(ex.map(lambda c: query_mast_spoc_obs(c, batch_size=250), chunks))
    obs = pd.concat([p for p in obs_parts if len(p)], ignore_index=True).drop_duplicates("obs_id")
    obs_2m = obs[obs["dataURL"].str.endswith("_lc.fits") & (obs["t_exptime"] >= 100) & (obs["t_exptime"] <= 140)]
    obs_20s = obs[obs["dataURL"].str.endswith("_fast-lc.fits") & (obs["t_exptime"] >= 15) & (obs["t_exptime"] <= 25)]

    print(f"   Matched MAST SPOC light curves: {len(obs):,} total files across {obs['tic_int'].nunique():,} unique NEW TICs!", flush=True)
    print(f"     2-min  (120s): {len(obs_2m):,} sector-files across {obs_2m['tic_int'].nunique():,} TICs", flush=True)
    print(f"     20-sec ( 20s): {len(obs_20s):,} sector-files across {obs_20s['tic_int'].nunique():,} TICs", flush=True)

    # Build prioritized unified target table
    have_spoc = set(obs["tic_int"].unique().tolist())
    w_dedup = wtoi.sort_values(["weird_subtag", "st_tmag"], ascending=[True, True]).drop_duplicates("tic_int")
    w_spoc = w_dedup[w_dedup["tic_int"].isin(have_spoc)].copy()
    n_spoc = near[near["tic_int"].isin(have_spoc)].copy()

    print(f"\n   SPOC coverage by population:", flush=True)
    print(f"     WEIRD_TOI_BIN (SINGLE_TRANSIT / APC / FP) with SPOC: {len(w_spoc):,} TICs -> {w_spoc['weird_subtag'].value_counts().to_dict()}", flush=True)
    print(f"     UNSELECTED_50PC (d <= 50 pc, non-confirmed-planet) with SPOC: {len(n_spoc):,} TICs", flush=True)

    wtoi.to_parquet(out_dir / "weird_tois.parquet", index=False)
    near.to_parquet(out_dir / "nearby_50pc_tic.parquet", index=False)
    obs.to_parquet(out_dir / "mast_spoc_unselected_obs.parquet", index=False)


if __name__ == "__main__":
    main()
