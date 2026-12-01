"""Inventory all NASA confirmed transiting exoplanets with TESS SPOC 2-min and 20-sec light curves."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.mast import query_confirmed_transiting_planets, query_mast_spoc_obs


def main() -> None:
    out_dir = Path("outputs/inventory")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Querying NASA Exoplanet Archive confirmed transiting planets (Tmag <= 13.5)...", flush=True)
    pl = query_confirmed_transiting_planets(max_tmag=13.5)
    print(f"   Found {len(pl):,} confirmed transiting planets across {pl['tic_int'].nunique():,} unique TIC hosts.", flush=True)

    # Also ensure BD+05 4868 A (TIC 376759827 / known disintegrating planet control if not in pscomppars yet!) is noted
    bd_check = pl[pl["hostname"].astype(str).str.contains("BD\+05 4868|AU Mic|WASP-121|LHS 1140|TOI-700|LTT 1445", case=False, na=False)]
    print(f"   Notable benchmark hosts in NASA table ({len(bd_check)} rows):", list(bd_check["hostname"].unique()[:12]), flush=True)

    print("2. Batch-querying MAST CAOM for SPOC 2-min & 20-sec timeseries...", flush=True)
    obs = query_mast_spoc_obs(pl["tic_int"].unique().tolist(), batch_size=250)
    print(f"   Total MAST SPOC obs rows: {len(obs):,} across {obs['tic_int'].nunique():,} unique TICs!", flush=True)

    obs_2m = obs[(obs["t_exptime"] >= 100) & (obs["t_exptime"] <= 140)].copy()
    obs_20s = obs[(obs["t_exptime"] >= 15) & (obs["t_exptime"] <= 25)].copy()
    print(f"   SPOC 2-min  (120s): {len(obs_2m):,} sector-files across {obs_2m['tic_int'].nunique():,} unique hosts", flush=True)
    print(f"   SPOC 20-sec ( 20s): {len(obs_20s):,} sector-files across {obs_20s['tic_int'].nunique():,} unique hosts", flush=True)

    # Save inventory tables
    pl.to_parquet(out_dir / "confirmed_transiting_planets.parquet", index=False)
    obs.to_parquet(out_dir / "mast_spoc_obs.parquet", index=False)

    # Summary by host sector count
    sec_counts = obs_2m.groupby("tic_int")["sector"].nunique().rename("n_sectors_2m")
    sec_20s = obs_20s.groupby("tic_int")["sector"].nunique().rename("n_sectors_20s")
    hosts = (
        pl.sort_values("pl_trandep", ascending=False)
        .groupby("tic_int", as_index=False)
        .agg(
            hostname=("hostname", "first"),
            n_planets=("pl_name", "nunique"),
            sy_dist=("sy_dist", "first"),
            sy_tmag=("sy_tmag", "first"),
            st_teff=("st_teff", "first"),
            max_trandep_pct=("pl_trandep", "max"),
        )
        .merge(sec_counts, on="tic_int", how="left")
        .merge(sec_20s, on="tic_int", how="left")
    )
    hosts["n_sectors_2m"] = hosts["n_sectors_2m"].fillna(0).astype(int)
    hosts["n_sectors_20s"] = hosts["n_sectors_20s"].fillna(0).astype(int)
    hosts = hosts[hosts["n_sectors_2m"] >= 1].sort_values(["sy_tmag", "n_sectors_2m"], ascending=[True, False])
    hosts.to_parquet(out_dir / "spoc_hosts.parquet", index=False)

    print(f"\n   Unique confirmed transiting hosts with SPOC 2-min data: {len(hosts):,}", flush=True)
    print(f"   Hosts with >= 2 sectors (2-min): {(hosts['n_sectors_2m'] >= 2).sum():,}", flush=True)
    print(f"   Hosts with >= 1 sector (20-sec): {(hosts['n_sectors_20s'] >= 1).sum():,}", flush=True)
    print("\n   Top 12 brightest confirmed transiting hosts in TESS SPOC:", flush=True)
    print(hosts.head(12).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
