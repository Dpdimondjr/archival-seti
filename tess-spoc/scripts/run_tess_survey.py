"""Streaming TESS SPOC High-Cadence (2-min & 20-sec) 3-Mode Technosignature Survey.

Runs across all 2,146 confirmed transiting exoplanet host stars (Tmag <= 13.5) in MAST SPOC:
  - Mode 1: Non-Keplerian / Asymmetric Transit Morphology (Arnold 2005), Transit-Cloaking
            (Kipping & Teachey 2016), & Epoch-to-Epoch Variable-Depth Swarms
  - Mode 2: Out-of-Transit Boyajian-Style Aperiodic / Asymmetric Dipper Hunter (2-min)
  - Mode 3: Non-FRED Symmetric / Flat-Top Optical Pulse Hunter (20-sec + 2-min)

Zero raw FITS files saved to disk; resumable checkpointing every 50 hosts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from tessseti.anomalies import search_aperiodic_dippers, search_non_fred_pulses
from tessseti.mast import fetch_spoc_lightcurve
from tessseti.morphology import analyze_transit_morphology


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_hdr = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if write_hdr:
            w.writeheader()
        w.writerows(rows)


def process_host(
    tic_int: int,
    hostname: str,
    planets: list[dict],
    urls_2m: list[str],
    urls_20s: list[str],
) -> tuple[int, list[dict], list[dict], list[dict], int, str | None]:
    m1_rows: list[dict] = []
    m2_rows: list[dict] = []
    m3_rows: list[dict] = []
    n_files = 0
    try:
        # 1. Stream 2-min sectors into memory (max 6 most recent per host)
        lcs_2m = []
        for u in urls_2m:
            try:
                lcs_2m.append(fetch_spoc_lightcurve(u, timeout=45))
                n_files += 1
            except Exception:  # noqa: BLE001
                continue

        if lcs_2m:
            # Mode 1: every confirmed transiting planet on this host
            for pl in planets:
                res = analyze_transit_morphology(lcs_2m, pl, n_null_phases=6)
                if res is not None:
                    m1_rows.append(res)

            # Mode 2: out-of-transit Boyajian-style aperiodic dippers across every 2-min sector
            for lc in lcs_2m:
                dips = search_aperiodic_dippers(lc, known_planets=planets, z_thresh=12.0, min_depth=0.0025, max_hits=4)
                for d in dips:
                    d["hostname"] = hostname
                    m2_rows.append(d)

            # Mode 3 on 2-min sectors ONLY if host has no 20-sec fast-cadence data (keeps runtime crisp!)
            if not urls_20s:
                for lc in lcs_2m[:3]:
                    pulses = search_non_fred_pulses(lc, z_thresh=12.0, min_amp=0.005, max_hits=15)
                    for p in pulses:
                        if p["vet_pass"] or p["delta_bic_sq_vs_fred"] > 10.0:
                            p["hostname"] = hostname
                            m3_rows.append(p)

        # 2. Stream 20-sec fast-cadence sectors (up to 3 most recent) for Mode 3 optical pulses!
        for u in urls_20s:
            try:
                lc20 = fetch_spoc_lightcurve(u, timeout=45)
                n_files += 1
            except Exception:  # noqa: BLE001
                continue
            pulses = search_non_fred_pulses(lc20, z_thresh=12.0, min_amp=0.005, max_hits=20)
            for p in pulses:
                if p["vet_pass"] or p["delta_bic_sq_vs_fred"] > 10.0:
                    p["hostname"] = hostname
                    m3_rows.append(p)

        return tic_int, m1_rows, m2_rows, m3_rows, n_files, None
    except Exception as exc:  # noqa: BLE001
        return tic_int, [], [], [], n_files, str(exc)[:180]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-sectors-2m", type=int, default=5)
    ap.add_argument("--max-sectors-20s", type=int, default=3)
    ap.add_argument("--limit-hosts", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="outputs/survey")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    inv_dir = Path("outputs/inventory")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pl_df = pd.read_parquet(inv_dir / "confirmed_transiting_planets.parquet")
    obs_df = pd.read_parquet(inv_dir / "mast_spoc_obs.parquet")
    hosts_df = pd.read_parquet(inv_dir / "spoc_hosts.parquet")

    obs_df["dataURL"] = obs_df["dataURL"].astype(str)
    obs_2m = obs_df[obs_df["dataURL"].str.endswith("_lc.fits") & (obs_df["t_exptime"] >= 100) & (obs_df["t_exptime"] <= 140)].sort_values("sector", ascending=False)
    obs_20s = obs_df[obs_df["dataURL"].str.endswith("_fast-lc.fits") & (obs_df["t_exptime"] >= 15) & (obs_df["t_exptime"] <= 25)].sort_values("sector", ascending=False)

    map_2m = obs_2m.groupby("tic_int")["dataURL"].apply(lambda s: s.drop_duplicates().head(args.max_sectors_2m).tolist()).to_dict()
    map_20s = obs_20s.groupby("tic_int")["dataURL"].apply(lambda s: s.drop_duplicates().head(args.max_sectors_20s).tolist()).to_dict()
    map_pl = {int(k): g.to_dict("records") for k, g in pl_df.groupby("tic_int")}

    # Keep only hosts with at least 1 valid *_lc.fits or *_fast-lc.fits file
    hosts_df = hosts_df[hosts_df["tic_int"].isin(set(map_2m.keys()) | set(map_20s.keys()))].reset_index(drop=True)
    if args.limit_hosts > 0:
        hosts_df = hosts_df.head(args.limit_hosts)

    done_path = out_dir / "done_tics.txt"
    done_tics = {int(x.strip()) for x in done_path.read_text().splitlines() if x.strip().isdigit()} if done_path.exists() else set()
    todo = hosts_df[~hosts_df["tic_int"].isin(done_tics)].reset_index(drop=True)

    tot_2m = sum(len(map_2m.get(int(t), [])) for t in todo["tic_int"])
    tot_20s = sum(len(map_20s.get(int(t), [])) for t in todo["tic_int"])
    print(
        f"=== TESS SPOC HIGH-CADENCE 3-MODE TECHNOSIGNATURE SURVEY ===\n"
        f"  Unique confirmed exoplanet hosts: {len(hosts_df):,} ({len(todo):,} remaining, {len(done_tics):,} done)\n"
        f"  Queued SPOC sector-files: {tot_2m:,} (2-min) + {tot_20s:,} (20-sec) = {tot_2m + tot_20s:,} total\n"
        f"  Workers: {args.workers} | Streaming in-memory (0 raw FITS stored on disk)",
        flush=True,
    )

    m1_csv = out_dir / "mode1_morphology.csv"
    m2_csv = out_dir / "mode2_dippers.csv"
    m3_csv = out_dir / "mode3_pulses.csv"
    err_csv = out_dir / "errors.csv"

    t0 = time.time()
    n_ok = 0
    n_err = 0
    n_files_tot = 0
    n_m1 = 0
    n_m2_vet = 0
    n_m3_vet = 0
    b1, b2, b3, be, bd = [], [], [], [], []

    def _flush() -> None:
        nonlocal b1, b2, b3, be, bd
        _append_csv(m1_csv, b1)
        _append_csv(m2_csv, b2)
        _append_csv(m3_csv, b3)
        _append_csv(err_csv, be)
        if bd:
            with done_path.open("a") as fh:
                for x in bd:
                    fh.write(f"{x}\n")
        b1, b2, b3, be, bd = [], [], [], [], []

    tasks = [
        (
            int(r["tic_int"]),
            str(r["hostname"]),
            map_pl.get(int(r["tic_int"]), []),
            map_2m.get(int(r["tic_int"]), []),
            map_20s.get(int(r["tic_int"]), []),
        )
        for _, r in todo.iterrows()
    ]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_host, *t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), start=1):
            tic_int, r1, r2, r3, nf, err = fut.result()
            n_files_tot += nf
            if err is not None:
                n_err += 1
                be.append({"tic_int": tic_int, "error": err})
            else:
                n_ok += 1
                bd.append(tic_int)
                b1.extend(r1)
                b2.extend(r2)
                b3.extend(r3)
                n_m1 += len(r1)
                n_m2_vet += sum(1 for x in r2 if x["vet_pass"])
                n_m3_vet += sum(1 for x in r3 if x["vet_pass"])

            if k % 50 == 0 or k == len(tasks):
                _flush()
                dt_min = max((time.time() - t0) / 60.0, 1e-6)
                rate = k / dt_min
                eta = (len(tasks) - k) / max(rate, 1e-6)
                print(
                    f"  [{k:4d}/{len(tasks):4d}] ok={n_ok:4d} err={n_err:2d} files={n_files_tot:5d} | "
                    f"M1_pl={n_m1:4d} M2_vet={n_m2_vet:3d} M3_vet={n_m3_vet:3d} | "
                    f"{rate:5.1f} hosts/min | ETA {eta:4.1f} min",
                    flush=True,
                )

    print(
        f"\n[DONE] TESS survey finished in {(time.time() - t0)/60.0:.1f} min: "
        f"hosts={n_ok}/{len(tasks)} err={n_err} files={n_files_tot} M1_planets={n_m1} M2_vet={n_m2_vet} M3_vet={n_m3_vet}",
        flush=True,
    )


if __name__ == "__main__":
    main()
