"""Streaming TESS SPOC Unselected Nearby (d <= 50 pc) + Weird TOI (Single-Transit / APC / FP) Survey.

Runs upgraded Mode 2 (Boyajian-style aperiodic/asymmetric dipper hunter with dip_to_iqr >= 4 &
shoulder vetoes + within-sector periodic EB tagging) and Mode 3 (20-sec / 2-min non-FRED square
pulse hunter with pulse_to_iqr >= 5 & dual-shoulder gap vetoes).

Zero raw FITS files saved to disk; resumable checkpointing every 100 stars.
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


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_hdr = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if write_hdr:
            w.writeheader()
        w.writerows(rows)


def _tag_periodic_eb(dips: list[dict]) -> None:
    """Flag obvious regular eclipsing binaries when >=3 similar-depth dips appear periodically in one sector."""
    by_sec: dict[int, list[dict]] = {}
    for d in dips:
        by_sec.setdefault(int(d["sector"]), []).append(d)
    for sdips in by_sec.values():
        if len(sdips) < 3:
            for d in sdips:
                d["sec_n_dips"] = len(sdips)
                d["is_periodic_eb"] = False
            continue
        ts = np.sort([float(d["t0_btjd"]) for d in sdips])
        dts = np.diff(ts)
        # Check if intervals are nearly uniform (or integer multiples of min interval)
        dt_min = float(np.min(dts))
        is_eb = False
        if dt_min > 0.15:
            ratios = dts / dt_min
            err = np.abs(ratios - np.round(ratios))
            if np.all(err < 0.08):
                is_eb = True
        for d in sdips:
            d["sec_n_dips"] = len(sdips)
            d["is_periodic_eb"] = is_eb


def process_star(
    tic_int: int,
    meta: dict,
    urls_2m: list[str],
    urls_20s: list[str],
) -> tuple[int, list[dict], list[dict], int, str | None]:
    m2_rows: list[dict] = []
    m3_rows: list[dict] = []
    n_files = 0
    try:
        for u in urls_2m:
            try:
                lc = fetch_spoc_lightcurve(u, timeout=45)
                n_files += 1
            except Exception:  # noqa: BLE001
                continue
            dips = search_aperiodic_dippers(lc, known_planets=None, z_thresh=12.0, min_depth=0.003, max_hits=6)
            for d in dips:
                if d["vet_pass"]:
                    d.update(meta)
                    m2_rows.append(d)
            if not urls_20s:
                pulses = search_non_fred_pulses(lc, z_thresh=12.0, min_amp=0.006, max_hits=15)
                for p in pulses:
                    if p["vet_pass"]:
                        p.update(meta)
                        m3_rows.append(p)

        _tag_periodic_eb(m2_rows)

        for u in urls_20s:
            try:
                lc20 = fetch_spoc_lightcurve(u, timeout=45)
                n_files += 1
            except Exception:  # noqa: BLE001
                continue
            pulses = search_non_fred_pulses(lc20, z_thresh=12.0, min_amp=0.006, max_hits=20)
            for p in pulses:
                if p["vet_pass"]:
                    p.update(meta)
                    m3_rows.append(p)

        return tic_int, m2_rows, m3_rows, n_files, None
    except Exception as exc:  # noqa: BLE001
        return tic_int, [], [], n_files, str(exc)[:180]


def build_target_queue(out_dir: Path) -> tuple[pd.DataFrame, dict[int, list[str]], dict[int, list[str]]]:
    wtoi = pd.read_parquet(out_dir / "weird_tois.parquet")
    near = pd.read_parquet(out_dir / "nearby_50pc_tic.parquet")
    obs = pd.read_parquet(out_dir / "mast_spoc_unselected_obs.parquet")

    obs["dataURL"] = obs["dataURL"].astype(str)
    obs_2m = obs[obs["dataURL"].str.endswith("_lc.fits") & (obs["t_exptime"] >= 100) & (obs["t_exptime"] <= 140)].sort_values("sector", ascending=False)
    obs_20s = obs[obs["dataURL"].str.endswith("_fast-lc.fits") & (obs["t_exptime"] >= 15) & (obs["t_exptime"] <= 25)].sort_values("sector", ascending=False)
    have_spoc = set(obs_2m["tic_int"].unique().tolist()) | set(obs_20s["tic_int"].unique().tolist())

    # Priority: 1=SINGLE_TRANSIT_TOI, 2=TOI_APC, 3=UNSELECTED_50PC (closest first!), 4=TOI_FP/FA
    prio_map = {"SINGLE_TRANSIT_TOI": 1, "TOI_APC": 2, "TOI_FP": 4, "TOI_FA": 4}
    w_dedup = wtoi.copy()
    w_dedup["tier_order"] = w_dedup["weird_subtag"].map(prio_map).fillna(4).astype(int)
    w_dedup = w_dedup.sort_values(["tier_order", "st_tmag"]).drop_duplicates("tic_int")
    w_rows = pd.DataFrame(
        {
            "tic_int": w_dedup["tic_int"].astype(np.int64),
            "sample_tag": w_dedup["weird_subtag"].astype(str),
            "tier_order": w_dedup["tier_order"].astype(int),
            "toi_id": w_dedup["toi"].astype(str),
            "dist_pc": pd.to_numeric(w_dedup["st_dist"], errors="coerce"),
            "tmag": pd.to_numeric(w_dedup["st_tmag"], errors="coerce"),
            "teff": pd.to_numeric(w_dedup["st_teff"], errors="coerce"),
            "gaia_id": "",
        }
    )

    n_rows = pd.DataFrame(
        {
            "tic_int": near["tic_int"].astype(np.int64),
            "sample_tag": "UNSELECTED_50PC",
            "tier_order": 3,
            "toi_id": "",
            "dist_pc": pd.to_numeric(near["dist_pc"], errors="coerce"),
            "tmag": pd.to_numeric(near["Tmag"], errors="coerce"),
            "teff": pd.to_numeric(near["Teff"], errors="coerce"),
            "gaia_id": near["GAIA"].fillna("").astype(str),
        }
    )

    # Merge Gaia IDs onto weird TOIs if they overlap with 50 pc
    comb = pd.concat([w_rows, n_rows], ignore_index=True)
    comb = comb[comb["tic_int"].isin(have_spoc)].sort_values(["tier_order", "dist_pc", "tmag"]).drop_duplicates("tic_int").reset_index(drop=True)
    comb.to_parquet(out_dir / "targets_unselected.parquet", index=False)

    map_2m = obs_2m.groupby("tic_int")["dataURL"].apply(lambda s: s.drop_duplicates().tolist()).to_dict()
    map_20s = obs_20s.groupby("tic_int")["dataURL"].apply(lambda s: s.drop_duplicates().tolist()).to_dict()
    return comb, map_2m, map_20s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-sectors-2m", type=int, default=2)
    ap.add_argument("--max-sectors-20s", type=int, default=1)
    ap.add_argument("--max-dist-pc", type=float, default=35.0)
    ap.add_argument("--out-dir", type=str, default="outputs/unselected")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    out_dir = Path(args.out_dir)
    targets, map_2m, map_20s = build_target_queue(out_dir)
    # Always include ALL Weird TOIs (SINGLE_TRANSIT, APC, FP, FA); filter UNSELECTED_50PC by --max-dist-pc
    targets = targets[(targets["sample_tag"] != "UNSELECTED_50PC") | (targets["dist_pc"] <= args.max_dist_pc)].reset_index(drop=True)

    done_path = out_dir / "done_tics.txt"
    done_tics = {int(x.strip()) for x in done_path.read_text().splitlines() if x.strip().isdigit()} if done_path.exists() else set()
    todo = targets[~targets["tic_int"].isin(done_tics)].reset_index(drop=True)

    n2m = sum(min(args.max_sectors_2m, len(map_2m.get(int(t), []))) for t in todo["tic_int"])
    n20s = sum(min(args.max_sectors_20s, len(map_20s.get(int(t), []))) for t in todo["tic_int"])
    print(f"=== TESS UNSELECTED 50 PC + WEIRD TOI DISCOVERY SURVEY ===", flush=True)
    for tag, grp in targets.groupby("sample_tag", sort=False):
        print(f"  {tag:20s}: {len(grp):5,} unique SPOC stars", flush=True)
    print(f"  Total remaining: {len(todo):,} stars ({n2m:,} 2-min + {n20s:,} 20-sec = {n2m + n20s:,} files), workers={args.workers}", flush=True)

    m2_csv = out_dir / "unselected_mode2_dippers.csv"
    m3_csv = out_dir / "unselected_mode3_pulses.csv"
    err_csv = out_dir / "errors.csv"

    t0 = time.time()
    n_ok, n_err, n_files = 0, 0, 0
    n_m2_aper, n_m2_eb, n_m3 = 0, 0, 0
    b2, b3, be, bd = [], [], [], []

    def _flush() -> None:
        nonlocal b2, b3, be, bd
        _append_csv(m2_csv, b2)
        _append_csv(m3_csv, b3)
        _append_csv(err_csv, be)
        if bd:
            with done_path.open("a") as fh:
                for x in bd:
                    fh.write(f"{x}\n")
        b2, b3, be, bd = [], [], [], []

    tasks = []
    for _, r in todo.iterrows():
        tid = int(r["tic_int"])
        meta = {
            "sample_tag": str(r["sample_tag"]),
            "toi_id": str(r["toi_id"]),
            "dist_pc": float(r["dist_pc"]) if pd.notna(r["dist_pc"]) else np.nan,
            "tmag": float(r["tmag"]) if pd.notna(r["tmag"]) else np.nan,
            "teff": float(r["teff"]) if pd.notna(r["teff"]) else np.nan,
            "gaia_id": str(r["gaia_id"]),
        }
        tasks.append((tid, meta, map_2m.get(tid, [])[: args.max_sectors_2m], map_20s.get(tid, [])[: args.max_sectors_20s]))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_star, *t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), start=1):
            tid, r2, r3, nf, err = fut.result()
            n_files += nf
            if err is not None:
                n_err += 1
                be.append({"tic_int": tid, "error": err})
            else:
                n_ok += 1
                bd.append(tid)
                b2.extend(r2)
                b3.extend(r3)
                n_m2_aper += sum(1 for x in r2 if not x.get("is_periodic_eb", False))
                n_m2_eb += sum(1 for x in r2 if x.get("is_periodic_eb", False))
                n_m3 += len(r3)

            if k % 100 == 0 or k == len(tasks):
                _flush()
                dt_min = max((time.time() - t0) / 60.0, 1e-6)
                rate = k / dt_min
                eta = (len(tasks) - k) / max(rate, 1e-6)
                print(
                    f"  [{k:5d}/{len(tasks):5d}] ok={n_ok:5d} err={n_err:2d} files={n_files:5d} | "
                    f"M2_aper={n_m2_aper:4d} (EB={n_m2_eb:4d}) M3_pulse={n_m3:3d} | "
                    f"{rate:5.1f} stars/min | ETA {eta:4.1f} min",
                    flush=True,
                )

    print(
        f"\n[DONE] Unselected TESS survey finished in {(time.time() - t0)/60.0:.1f} min: "
        f"stars={n_ok}/{len(tasks)} err={n_err} files={n_files} M2_aper={n_m2_aper} M2_eb={n_m2_eb} M3_pulse={n_m3}",
        flush=True,
    )


if __name__ == "__main__":
    main()
